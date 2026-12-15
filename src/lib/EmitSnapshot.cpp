// EmitSnapshot.cpp

#include "ContiguityAnalysis.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace mlir::linalg;

namespace attribution {

static llvm::json::Value dimValue(int64_t d) {
    if (ShapedType::isDynamic(d))
        return nullptr;
    return d;
}

static llvm::json::Array dimArray(llvm::ArrayRef<int64_t> xs) {
    llvm::json::Array a;
    for (int64_t x : xs)
        a.push_back(dimValue(x));
    return a;
}

LogicalResult emitSnapshot(const ModuleSnapshot &snap, llvm::StringRef path) {
    std::error_code ec;
    llvm::raw_fd_ostream out(path, ec, llvm::sys::fs::OF_Text);
    if (ec) {
        llvm::errs() << "cannot open snapshot file '" << path << "': " << ec.message() << "\n";
    return failure();
    }

    llvm::json::Array opsJson;
    for (const OpSnapshot& op : snap.ops) {
        llvm::json::Array operandsJson;
        for (const OperandRecord& r : op.operands) {
            operandsJson.push_back(llvm::json::Object{
                {"operand_number", static_cast<int64_t>(r.operandNumber)},
                {"role", r.role},
                {"tag", r.tag},
                {"shape", dimArray(r.shape)},
                {"indexing_map", r.indexingMap},
                {"assumed_strides", dimArray(r.assumedStrides)},
                {"iteration_coeffs", dimArray(r.iterationCoeffs)},
                {"offset_expr", r.offsetExpr},
                {"innermost_coeff", r.innermostCoeff},
                {"verdict", toString(r.verdict)},
            });

            if (snap.followSliceChain) {
                llvm::json::Object& o = *operandsJson.back().getAsObject();
                o["layout_source"] = toString(r.layoutSource);
                o["root_shape"] = dimArray(r.rootShape);
                o["chain_depth"] = static_cast<int64_t>(r.chainDepth);
            }
        }

        llvm::json::Object sodaJson{
            {"formula", "A = innermost_arith_ops * product(loop_extents)"},
            {"citation", "Agostini et al., ICCAD 2022, section 3.1"},
            {"memory_term", nullptr},
            {"num_loops", static_cast<int64_t>(op.soda.numLoops)},
            {"loop_extents", dimArray(op.soda.loopExtents)},
            {"innermost_arith_ops",
                static_cast<int64_t>(op.soda.innermostArithOps)},
            {"counted_ops", llvm::json::Array(op.soda.countedOps)},
        };
        if (op.soda.intensity)
            sodaJson["intensity"] = *op.soda.intensity;
        else
            sodaJson["intensity"] = nullptr;

        llvm::json::Array iterTypes;
        for (const std::string &s : op.iteratorTypes)
            iterTypes.push_back(s);

        opsJson.push_back(llvm::json::Object{
            {"op_name", op.opName},
            {"loc", op.loc},
            {"iterator_types", std::move(iterTypes)},
            {"num_loops", static_cast<int64_t>(op.numLoops)},
            {"innermost_dim", static_cast<int64_t>(op.innermostDim)},
            {"innermost_is_reduction", op.innermostIsReduction},
            {"operands", std::move(operandsJson)},
            {"soda_baseline", std::move(sodaJson)},
        }); 
    }

    llvm::json::Object root{
        {"schema", snap.followSliceChain ? "prediction.snapshot/v2"
                                       : "prediction.snapshot/v1"},
        {"assumed_layout", toString(snap.assumedLayout)},
        {"assumed_layout_note",
            "Contiguity = layout o indexing_map. At Linalg-on-tensors only the "
            "indexing map exists; the assumed layout is an assumption, not a "
            "measurement. Verdicts are valid conditional on the bufferizer "
            "choosing this layout."},
        {"input", snap.inputPath},
        {"ops", std::move(opsJson)},
    };
    if (snap.followSliceChain)
        root["follow_slice_chain"] = true;

    out << llvm::formatv("{0:2}", llvm::json::Value(std::move(root))) << "\n";
    out.flush();
    return success();
}

namespace {

struct ContiguitySnapshotPass : 
    public PassWrapper<ContiguitySnapshotPass, OperationPass<ModuleOp>> {
        MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ContiguitySnapshotPass)

        ContiguitySnapshotPass() = default;
        ContiguitySnapshotPass(const ContiguitySnapshotPass& other) : 
            PassWrapper(other) {}
        
        StringRef getArgument() const final { return "contiguity-snapshot"; }
        StringRef getDescription() const final {
            return "Per-operand contiguity estimate under an assumed layout plus the SODA-OPT op-count baseline";
        }

        void getDependentDialects(DialectRegistry& registry) const override {
            registry.insert<linalg::LinalgDialect>();
        }

        Option<std::string> snapshotFile {
            *this, "snapshot-file",
            llvm::cl::desc("Path to write JSON sidecar for contiguity assessment."),
            llvm::cl::init("")
        };

        Option<bool> followSliceChain{
            *this, "follow-slice-chain",
            llvm::cl::desc("Compose tensor.extract_slice geometry into the layout factor. "
                           "Off by default."),
            llvm::cl::init(false)
        };

        void runOnOperation() override {
            ModuleOp module = getOperation();

            if (snapshotFile.empty()) {
                module.emitError() << "contiguity-snapshot requires snapshot-file=<path>";
                return signalPassFailure();
            }

            ModuleSnapshot snap;
            snap.assumedLayout = AssumedLayout::RowMajorIdentity;
            snap.followSliceChain = followSliceChain;
            snap.inputPath = "<stdin-or-file>";

            AnalysisOptions opts;
            opts.assumedLayout = snap.assumedLayout;
            opts.followSliceChain = followSliceChain;
            module.walk([&](LinalgOp op) {
                if (insideTransformScript(op) || !op.hasPureTensorSemantics())
                    return;
                snap.ops.push_back(analyzeLinalgOp(op, opts));
            });

            if (failed(emitSnapshot(snap, snapshotFile)))
                return signalPassFailure();
        }
};

} // namespace

std::unique_ptr<Pass> createContiguitySnapshotPass() {
    return std::make_unique<ContiguitySnapshotPass>();
}

void registerAttributionPasses() {
    PassRegistration<ContiguitySnapshotPass>();
}

} // namespace attribution