// MemoryAttribution.cpp

#include "MemoryAttribution.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/Support/FileSystem.h"

#include <chrono>
#include <limits>

using namespace mlir;

namespace attribution {

namespace {

// Collects every distinct Pass instance that executes inside the probe PassManager,
// including passes inside nested OpPassManagers (e.g. func.func(...)), without
// needing private MLIR PassDetail headers.
class ProbePassCollector : public PassInstrumentation {
public:
    explicit ProbePassCollector(llvm::SmallPtrSetImpl<Pass*>& seen) : seen(seen) {}

    void runAfterPass(Pass* pass, Operation*) override {
        if (pass->getName() != "mlir::detail::OpToOpPassAdaptor")
            seen.insert(pass);
    }

private:
    llvm::SmallPtrSetImpl<Pass*>& seen;
};

} // namespace

std::unique_ptr<MemoryAttributionInstrumentation> MemoryAttributionInstrumentation::
    create(MLIRContext* context, AttributionConfig config, std::string& error) {

        if (config.outPath.empty()) {
            error = "attrib-opt: --attrib-out=<file.jsonl> is required";
            return nullptr;
        }
        std::error_code ec;
        auto out = std::make_unique<llvm::raw_fd_ostream>(config.outPath, ec, llvm::sys::fs::OF_Text);

        if (ec) {
            error = "attrib-opt: cannot open '" + config.outPath + "': " + ec.message();
            return nullptr;
        }
        if (config.probeEnabled) {
            if (config.probePipeline.empty()) {
                error = "attrib-opt: --attrib-probe-pipeline is required unless --attrib-probe=false";
                return nullptr;
            }

            // validate up front and load dialects now in case of failure later
            PassManager pm(context, ModuleOp::getOperationName());
            std::string msg;
            llvm::raw_string_ostream os(msg);
            if (failed(parsePassPipeline(config.probePipeline, pm, os))) {
                error = "attrib-opt: probe pipeline does not parse: " + msg;
                return nullptr;
            }
            DialectRegistry reg;
            pm.getDependentDialects(reg);
            context->appendDialectRegistry(reg);
            for (StringRef name : reg.getDialectNames())
                context->getOrLoadDialect(name);
        }
        auto inst = std::unique_ptr<MemoryAttributionInstrumentation>(
            new MemoryAttributionInstrumentation(std::move(config), std::move(out)));
        inst->writeHeader();

        return inst;
}

MemoryAttributionInstrumentation::MemoryAttributionInstrumentation(
    AttributionConfig config, std::unique_ptr<llvm::raw_fd_ostream> out)
    : config(std::move(config)), out(std::move(out)) {}

MemoryAttributionInstrumentation::~MemoryAttributionInstrumentation() {
    if (!stack.empty())
        writeRecord(llvm::json::Object{
            {"status", "unclosed-frames"},
            {"count", static_cast<int64_t>(stack.size())},
        });
    out->flush();
}

bool MemoryAttributionInstrumentation::isAdaptor(Pass* pass) const {
    // aligned with PassWrapper::getName() -> llvm::getTypeName<OpToOpAdaptor>() (Pass.h)
    if (config.fault == "no-adaptor-filter")
        return false;
    return pass->getName() == "mlir::detail::OpToOpPassAdaptor";
}

Operation* MemoryAttributionInstrumentation::measuredRoot(Operation* op) const {
    // measure whole top-level module
    Operation* root = op;
    while (Operation* parent = root->getParentOp())
        root = parent;
    return root;
}

static llvm::json::Object probeJson(const ProbeResult& probe) {
    llvm::json::Object obj{{"status", probe.status}};
    if (probe.status == "ok") {
        obj["num_buffer_alloc"] = probe.numBufferAlloc;
        obj["num_tensor_in_place"] = probe.numTensorInPlace;
        obj["num_tensor_out_of_place"] = probe.numTensorOutOfPlace;
        obj["layout_identity"] = probe.layoutIdentity;
        obj["layout_static_strided"] = probe.layoutStaticStrided;
        obj["layout_dynamic"] = probe.layoutDynamic;
        obj["layout_other"] = probe.layoutOther;
        obj["realized_contig_operands"] = probe.realizedContigOperands;
        obj["realized_invariant_operands"] = probe.realizedInvariantOperands;
        obj["realized_noncontig_operands"] = probe.realizedNoncontigOperands;
        obj["realized_indeterminate_operands"] = probe.realizedIndeterminateOperands;
        obj["realized_noncontig_volume"] = probe.realizedNoncontigVolume;
        obj["alloc_bytes"] = probe.allocBytes;
        obj["copy_bytes"] = probe.copyBytes;
        obj["dynamic_allocs"] = probe.dynamicAllocs;
        obj["dynamic_copies"] = probe.dynamicCopies;
    }

    if (!probe.diagnostic.empty())
        obj["diagnostic"] = probe.diagnostic;

    return obj;
}

llvm::json::Object MemoryAttributionInstrumentation::passJson(Pass* pass, Operation* op) const {
    std::string pipeline;
    {
        llvm::raw_string_ostream os(pipeline);
        pass->printAsTextualPipeline(os);
    }
    llvm::json::Object anchor{{"op", op->getName().getStringRef()}};
    if (auto symbol = dyn_cast<SymbolOpInterface>(op))
        anchor["symbol"] = symbol.getName();
    return llvm::json::Object{
        {"pass", llvm::json::Object{{"argument", pass->getArgument()},
                                    {"name", pass->getName()},
                                    {"pipeline", pipeline}}},
        {"anchor", std::move(anchor)},
    };
}

// Measurements

static std::optional<int64_t> memrefStaticBytes(MemRefType mt) {
    if (!mt || !mt.hasStaticShape() || !mt.getElementType().isIntOrFloat())
        return std::nullopt;
    int64_t elemBytes = (mt.getElementType().getIntOrFloatBitWidth() + 7) / 8;
    int64_t bytes = 0;
    if (__builtin_mul_overflow(mt.getNumElements(), elemBytes, &bytes))
        return std::nullopt;
    return bytes;
}

static void addSat(int64_t& dst, int64_t delta) {
    int64_t sum = 0;
    dst = __builtin_add_overflow(dst, delta, &sum) ? std::numeric_limits<int64_t>::max() : sum;
}

// Composes realized MemRefType strides with the LinalgOp's indexing map for the innermost dim.
// Returns std::nullopt if layout or map is unsupported or innermost coeff reads a dynamic stride.
static std::optional<int64_t> realizedInnermostCoeff(MemRefType mt, AffineMap phi, unsigned innermostDim) {
    if (!phi.isProjectedPermutation(true))
        return std::nullopt;
    SmallVector<int64_t> strides;
    int64_t offset = 0;
    if (failed(mt.getStridesAndOffset(strides, offset)))
        return std::nullopt;
    if (strides.size() != phi.getNumResults())
        return std::nullopt;
    int64_t coeff = 0;
    for (unsigned i = 0, e = phi.getNumResults(); i != e; ++i) {
        AffineExpr r = phi.getResult(i);
        if (auto dim = dyn_cast<AffineDimExpr>(r)) {
            if (dim.getPosition() == innermostDim) {
                if (ShapedType::isDynamic(strides[i]))
                    return std::nullopt;
                int64_t sum = 0;
                if (__builtin_add_overflow(coeff, strides[i], &sum))
                    return std::nullopt;
                coeff = sum;
            }
        } else if (!isa<AffineConstantExpr>(r)) {
            return std::nullopt;
        }
    }
    return coeff;
}

ProbeResult MemoryAttributionInstrumentation::probe(Operation* root) {
    ProbeResult result;
    auto t0 = std::chrono::steady_clock::now();
    MLIRContext* context = root->getContext();

    OwningOpRef<Operation*> owned;
    Operation* target = root;
    if (config.fault != "probe-original") {
        owned = root->clone();
        target = owned.get();
    }

    // fresh PassManager for each probe (stat values accumulate per Pass instance)
    PassManager pm(context, root->getName().getStringRef());
    std::string msg;
    llvm::raw_string_ostream out(msg);
    if (failed(parsePassPipeline(config.probePipeline, pm, out))) {
        result.status = "bad-pipeline";
        result.diagnostic = msg;
        return result;
    }

    llvm::SmallPtrSet<Pass*, 16> executedPasses;
    pm.addInstrumentation(std::make_unique<ProbePassCollector>(executedPasses));

    {
        bool haveErrorDiag = false;
        ScopedDiagnosticHandler handler(context, [&](Diagnostic& d) {
            // Preserve the first error over earlier warnings so warnings never mask failure causes.
            const bool isError = d.getSeverity() == DiagnosticSeverity::Error;
            if (result.diagnostic.empty() || (isError && !haveErrorDiag)) {
                result.diagnostic = d.str();
                haveErrorDiag = isError;
            }
            return success();
        });
        result.status = succeeded(pm.run(target)) ? "ok" : "failed";
    }

    // Read stats from every executed Pass instance (top-level and nested), accumulating across
    // distinct instances if a pass runs more than once in the probe pipeline.
    bool found = false;
    for (Pass* p : executedPasses) {
        for (Pass::Statistic* stat : p->getStatistics()) {
            StringRef name = stat->getName();
            int64_t val = static_cast<int64_t>(stat->getValue());
            if (name == "num-buffer-alloc") {
                result.numBufferAlloc += val;
                found = true;
            } else if (name == "num-tensor-in-place") {
                result.numTensorInPlace += val;
                found = true;
            } else if (name == "num-tensor-out-of-place") {
                result.numTensorOutOfPlace += val;
                found = true;
            }
        }
    }
    if (result.status == "ok" && !found)
        result.status = "no-stats";

    // Classify realized memref operand layouts.
    // A loop-indexed memref.subview has static strides with dynamic offset (offset: ?);
    // base offset does not affect stride contiguity, so only dynamic strides count as
    // layout_dynamic (matching validation/harness/linkage.py).
    if (result.status == "ok") {
        // Walk memref.alloc / memref.alloca / memref.copy to measure allocated & copied bytes.
        target->walk([&](Operation* op) {
            if (insideTransformScript(op))
                return;
            if (auto alloc = dyn_cast<memref::AllocOp>(op)) {
                if (auto b = memrefStaticBytes(alloc.getType()))
                    addSat(result.allocBytes, *b);
                else
                    ++result.dynamicAllocs;
            } else if (auto alloca = dyn_cast<memref::AllocaOp>(op)) {
                if (auto b = memrefStaticBytes(alloca.getType()))
                    addSat(result.allocBytes, *b);
                else
                    ++result.dynamicAllocs;
            } else if (auto copy = dyn_cast<memref::CopyOp>(op)) {
                auto mt = dyn_cast<MemRefType>(copy.getSource().getType());
                if (auto b = memrefStaticBytes(mt))
                    addSat(result.copyBytes, *b);
                else
                    ++result.dynamicCopies;
            }
        });

        target->walk([&](linalg::LinalgOp op) {
            if (insideTransformScript(op))
                return;
            unsigned numLoops = op.getNumLoops();
            unsigned innermostDim = numLoops == 0 ? 0 : numLoops - 1;
            std::optional<int64_t> weight = attribution::staticOpWeight(
                op, config.fault == "weight-no-loops");
            for (OpOperand& operand : op->getOpOperands()) {
                auto memType = dyn_cast<MemRefType>(operand.get().getType());
                if (!memType)
                    continue;
                if (memType.getLayout().isIdentity()) {
                    ++result.layoutIdentity;
                } else {
                    SmallVector<int64_t> strides;
                    int64_t offset;
                    if (failed(memType.getStridesAndOffset(strides, offset))) {
                        ++result.layoutOther;
                    } else {
                        bool dynamic = llvm::any_of(strides, ShapedType::isDynamic);
                        ++(dynamic ? result.layoutDynamic : result.layoutStaticStrided);
                    }
                }
                AffineMap phi = op.getMatchingIndexingMap(&operand);
                std::optional<int64_t> coeff = realizedInnermostCoeff(memType, phi, innermostDim);
                if (!coeff) {
                    ++result.realizedIndeterminateOperands;
                } else if (*coeff == 1) {
                    ++result.realizedContigOperands;
                } else if (*coeff == 0) {
                    ++result.realizedInvariantOperands;
                } else {
                    ++result.realizedNoncontigOperands;
                    if (weight)
                        addSat(result.realizedNoncontigVolume, *weight);
                }
            }
        });
    }

    // get duration
    result.ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0)
                    .count();
    return result;
}

std::shared_ptr<MemoryAttributionInstrumentation::Snapshot>
MemoryAttributionInstrumentation::snapshot(Operation* root) {
    OperationFingerPrint fp(root);
    for (const auto& cached : cache) {
        if (*cached->fingerprint == fp) {
            auto hit = std::make_shared<Snapshot>(*cached);
            hit->cacheHit = true;
            hit->result.ms = 0.0;
            return hit;
        }
    }
    auto snap = std::make_shared<Snapshot>();
    snap->fingerprint = fp;
    snap->summary = attribution::summarizeModule(
        root, config.aopts, config.fault == "weight-no-loops");

    if (config.probeEnabled)
        snap->result = probe(root);
    cache.push_back(snap);
    if (cache.size() > 8)
        cache.erase(cache.begin());
    return snap;
}

static llvm::json::Object snapshotJson(const attribution::ModuleSummary& summary,
                                       const ProbeResult& result, bool cacheHit) {
    return llvm::json::Object{
        {"summary", attribution::toJson(summary, true)},
        {"probe_result", probeJson(result)},
        {"cache_hit", cacheHit},
        {"probe_ms", result.ms},
    };
}

void MemoryAttributionInstrumentation::runBeforePass(Pass* pass, Operation* op) {
    if (isAdaptor(pass))
        return;

    Operation* root = measuredRoot(op);
    if (config.fault == "mutate")
        root->setAttr("attrib.fault", UnitAttr::get(root->getContext()));
    stack.push_back(Frame{pass, op, snapshot(root)});
}

void MemoryAttributionInstrumentation::runAfterPass(Pass* pass, Operation* op) {
    if (isAdaptor(pass))
        return;

    int64_t mySeq = seq++;
    if (stack.empty() || stack.back().pass != pass || stack.back().op != op) {
        llvm::json::Object record = passJson(pass, op);
        record["seq"] = mySeq;
        record["status"] = "unpaired";
        writeRecord(std::move(record));
        return;
    }
    Frame frame = stack.back();
    stack.pop_back();

    auto after = snapshot(measuredRoot(op));
    const attribution::ModuleSummary& summary0 = frame.before->summary;
    const attribution::ModuleSummary& summary1 = after->summary;
    const ProbeResult& result0 = frame.before->result;
    const ProbeResult& result1 = after->result;

    llvm::json::Object moduleSum{
        {"noncontig_volume", summary1.noncontigVolume - summary0.noncontigVolume},
        {"contig_volume", summary1.contigVolume - summary0.contigVolume},
        {"invariant_volume", summary1.invariantVolume - summary0.invariantVolume},
        {"soda_total", summary1.sodaTotal - summary0.sodaTotal},
        {"relayout_ops", summary1.relayoutOps - summary0.relayoutOps},
        {"linalg_tensor_ops", summary1.linalgTensorOps - summary0.linalgTensorOps},
        {"linalg_non_tensor_ops_skipped", summary1.linalgNonTensorOpsSkipped - summary0.linalgNonTensorOpsSkipped},
        {"unsupported_ops", summary1.unsupportedOps - summary0.unsupportedOps},
        {"unsupported_operands", summary1.unsupportedOperands - summary0.unsupportedOperands},
        {"intermediate_bytes", summary1.intermediateBytes - summary0.intermediateBytes},
        {"max_intermediate_bytes", summary1.maxIntermediateBytes - summary0.maxIntermediateBytes},
        {"intermediate_unsupported", summary1.intermediateUnsupported - summary0.intermediateUnsupported},
    };

    llvm::json::Value probeRes = nullptr;
    bool nonZeroRes = false;
    if (result0.status == "ok" && result1.status == "ok") {
        llvm::json::Object o{
            {"num_buffer_alloc", result1.numBufferAlloc - result0.numBufferAlloc},
            {"num_tensor_in_place", result1.numTensorInPlace - result0.numTensorInPlace},
            {"num_tensor_out_of_place", result1.numTensorOutOfPlace - result0.numTensorOutOfPlace},
            {"layout_identity", result1.layoutIdentity - result0.layoutIdentity},
            {"layout_static_strided", result1.layoutStaticStrided - result0.layoutStaticStrided},
            {"layout_dynamic", result1.layoutDynamic - result0.layoutDynamic},
            {"layout_other", result1.layoutOther - result0.layoutOther},
            {"realized_contig_operands", result1.realizedContigOperands - result0.realizedContigOperands},
            {"realized_invariant_operands", result1.realizedInvariantOperands - result0.realizedInvariantOperands},
            {"realized_noncontig_operands", result1.realizedNoncontigOperands - result0.realizedNoncontigOperands},
            {"realized_indeterminate_operands", result1.realizedIndeterminateOperands - result0.realizedIndeterminateOperands},
            {"realized_noncontig_volume", result1.realizedNoncontigVolume - result0.realizedNoncontigVolume},
            {"alloc_bytes", result1.allocBytes - result0.allocBytes},
            {"copy_bytes", result1.copyBytes - result0.copyBytes},
            {"dynamic_allocs", result1.dynamicAllocs - result0.dynamicAllocs},
            {"dynamic_copies", result1.dynamicCopies - result0.dynamicCopies},
        };
        nonZeroRes = result1.numBufferAlloc != result0.numBufferAlloc ||
                     result1.numTensorInPlace != result0.numTensorInPlace ||
                     result1.numTensorOutOfPlace != result0.numTensorOutOfPlace;
        probeRes = std::move(o);
    }

    bool nonZeroSum = summary1.noncontigVolume != summary0.noncontigVolume ||
                      summary1.contigVolume != summary0.contigVolume ||
                      summary1.invariantVolume != summary0.invariantVolume;

    if (config.fault == "drop-record" && !droppedOne && (nonZeroSum || nonZeroRes)) {
        droppedOne = true;
        return;
    }

    llvm::json::Object record = passJson(pass, op);
    record["seq"] = mySeq;
    record["status"] = "ok";
    record["ir_changed"] = *frame.before->fingerprint != *after->fingerprint;
    record["before"] = snapshotJson(summary0, result0, frame.before->cacheHit);
    record["after"] = snapshotJson(summary1, result1, after->cacheHit);
    record["delta"] = llvm::json::Object{{"summary", std::move(moduleSum)}, {"probe_result", std::move(probeRes)}};
    writeRecord(std::move(record));
}

void MemoryAttributionInstrumentation::runAfterPassFailed(Pass* pass,
                                                          Operation* op) {
    if (isAdaptor(pass))
        return;
    // The op may be invalid; record failure, no analysis
    if (!stack.empty() && stack.back().pass == pass && stack.back().op == op)
        stack.pop_back();
    llvm::json::Object record = passJson(pass, op);
    record["seq"] = seq++;
    record["status"] = "pass-failed";
    writeRecord(std::move(record));
}

void MemoryAttributionInstrumentation::writeHeader() {
    writeRecord(llvm::json::Object{
        {"schema", "attrib.run/v1"},
        {"llvm_version", LLVM_VERSION_STRING},
        {"probe", config.probeEnabled},
        {"probe_pipeline", config.probePipeline},
        {"prediction_options",
         llvm::json::Object{
             {"assumed_layout", toString(config.aopts.assumedLayout)},
             {"follow_slice_chain", config.aopts.followSliceChain}}},
        {"metric", moduleSummaryDefinition()},
        {"metric_footprint", intermediateFootprintDefinition()},
        {"threading", "disabled by attrib-opt (module-level probe at "
                      "function-anchored passes requires it)"},
        {"fault", config.fault},
    });
}

void MemoryAttributionInstrumentation::writeRecord(llvm::json::Object rec) {
    *out << llvm::json::Value(std::move(rec)) << "\n";
    out->flush();
}

} // namespace attribution
