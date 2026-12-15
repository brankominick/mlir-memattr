// ContiguityAnalysis.cpp

#include "ContiguityAnalysis.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace mlir::linalg;

namespace attribution {

const char* toString(Verdict v) {
    switch (v) {
    case Verdict::Contiguous:
        return "contiguous";
    case Verdict::Invariant:
        return "invariant";
    case Verdict::NonContiguous:
        return "non-contiguous";
    case Verdict::Scalar:
        return "scalar";
    case Verdict::UnsupportedDynamicShape:
        return "unsupported-dynamic-shape";
    case Verdict::UnsupportedSliceChain:
        return "unsupported-slice-chain";
    case Verdict::UnsupportedMap:
        return "unsupported-map";
    }
    return "unknown";
}

const char* toString(AssumedLayout l) {
    switch (l) {
    case AssumedLayout::RowMajorIdentity:
        return "row-major-identity";
    }
    return "unknown";
}

const char* toString(LayoutSource s) {
    switch (s) {
    case LayoutSource::OperandShape:
        return "operand-shape";
    case LayoutSource::SliceChainRoot:
        return "slice-chain-root";
    }
    return "unknown";
}

bool insideTransformScript(Operation* op) {
    for (Operation* p = op->getParentOp(); p; p = p->getParentOp())
        if (p->getDialect() && p->getDialect()->getNamespace() == "transform")
            return true;
    return false;
}

static bool mulChecked(int64_t a, int64_t b, int64_t& out) {
    return !__builtin_mul_overflow(a, b, &out);
}

// Computes dense row-major strides for a ranked shape.
// Dim 0 does not enter any stride calculation, so leading dynamic extent (?x64) still has
// static strides [64, 1] (aligned with validation/harness/ir.py). Inner dims (i >= 1) must be
// static and strictly positive so zero-sized inner dims cannot masquerade as stride-0 Invariant.
static std::optional<std::vector<int64_t>> rowMajorStrides(ArrayRef<int64_t> shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (size_t i = 1; i < shape.size(); ++i) {
        if (ShapedType::isDynamic(shape[i]) || shape[i] <= 0)
            return std::nullopt;
    }
    for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
        if (!mulChecked(strides[i + 1], shape[i + 1], strides[i]))
            return std::nullopt;
    }
    return strides;
}

namespace {

struct LayoutFactor {
    std::vector<int64_t> strides;
    std::vector<int64_t> rootShape;
    unsigned depth = 0;
    LayoutSource source = LayoutSource::OperandShape;
};
enum class LayoutStatus { Ok, DynamicShape, UnsupportedChain };
} // namespace

// Verify that a loop-carried iter_arg's yielded value is either the iter_arg itself or an
// in-place update chain (insert_slice, cast, DPS in-place update, or nested loop)
// rooted at the iter_arg so loop iterations do not swap in a tensor with different strides.
static bool yieldedPreservesIterArg(Value yielded, BlockArgument arg) {
    llvm::SmallDenseSet<Value, 8> visited;
    Value cur = yielded;
    while (visited.insert(cur).second) {
        if (cur == arg)
            return true;
        if (auto ins = cur.getDefiningOp<tensor::InsertSliceOp>()) {
            cur = ins.getDest();
            continue;
        }
        if (auto cast = cur.getDefiningOp<tensor::CastOp>()) {
            cur = cast.getSource();
            continue;
        }
        if (auto res = dyn_cast<OpResult>(cur)) {
            // In-place DPS update (e.g., K-tiled linalg.matmul accumulating into iter_arg).
            if (auto dps = dyn_cast<DestinationStyleOpInterface>(res.getOwner())) {
                if (res.getResultNumber() < dps.getNumDpsInits()) {
                    cur = dps.getDpsInitOperand(res.getResultNumber())->get();
                    continue;
                }
            }
            // Nested loop yielding the same carried tensor (e.g., outer scf.for -> inner scf.for).
            if (auto nestedLoop = dyn_cast<LoopLikeOpInterface>(res.getOwner())) {
                if (OpOperand* init = nestedLoop.getTiedLoopInit(res)) {
                    BlockArgument nestedArg = nestedLoop.getTiedLoopRegionIterArg(init);
                    OpOperand* nestedYield =
                        nestedArg ? nestedLoop.getTiedLoopYieldedValue(nestedArg) : nullptr;
                    if (nestedArg && nestedYield &&
                        yieldedPreservesIterArg(nestedYield->get(), nestedArg)) {
                        cur = init->get();
                        continue;
                    }
                }
            }
        }
        return false;
    }
    return false;
}

static LayoutStatus sliceChainLayout(Value v, LayoutFactor& out,
                                     llvm::SmallDenseSet<Value, 8>& visited) {
    if (!visited.insert(v).second)
        return LayoutStatus::UnsupportedChain;

    if (auto cast = v.getDefiningOp<tensor::CastOp>())
        return sliceChainLayout(cast.getSource(), out, visited);

    // Non-loop insert_slice writes into dest in place; preserve dest's strides.
    if (auto ins = v.getDefiningOp<tensor::InsertSliceOp>())
        return sliceChainLayout(ins.getDest(), out, visited);

    if (auto slice = v.getDefiningOp<tensor::ExtractSliceOp>()) {
        LayoutFactor parent;
        LayoutStatus st = sliceChainLayout(slice.getSource(), parent, visited);
        if (st != LayoutStatus::Ok)
            return st;
        ArrayRef<int64_t> sliceStrides = slice.getStaticStrides();
        llvm::SmallBitVector dropped = slice.getDroppedDims();
        if (sliceStrides.size() != parent.strides.size())
            return LayoutStatus::UnsupportedChain;
        out.strides.clear();
        for (unsigned i = 0, e = parent.strides.size(); i != e; ++i) {
            if (ShapedType::isDynamic(sliceStrides[i]))
                return LayoutStatus::UnsupportedChain;
            if (dropped.test(i))
                continue;
            int64_t composed = 0;
            if (!mulChecked(parent.strides[i], sliceStrides[i], composed))
                return LayoutStatus::UnsupportedChain;
            out.strides.push_back(composed);
        }
        out.rootShape = parent.rootShape;
        out.depth = parent.depth + 1;
        out.source = LayoutSource::SliceChainRoot;
        return LayoutStatus::Ok;
    }

    // Reshapes (expand_shape / collapse_shape) over any non-identity slice chain—including
    // slices carried through iter_args, scf.if, or DPS chains—are not modeled: fail closed.
    // Reshapes over dense OperandShape tensors remain dense row-major over the reshaped shape.
    if (auto exp = v.getDefiningOp<tensor::ExpandShapeOp>()) {
        LayoutFactor srcLf;
        LayoutStatus st = sliceChainLayout(exp.getSrc(), srcLf, visited);
        if (st != LayoutStatus::Ok)
            return st;
        if (srcLf.source == LayoutSource::SliceChainRoot)
            return LayoutStatus::UnsupportedChain;
    } else if (auto col = v.getDefiningOp<tensor::CollapseShapeOp>()) {
        LayoutFactor srcLf;
        LayoutStatus st = sliceChainLayout(col.getSrc(), srcLf, visited);
        if (st != LayoutStatus::Ok)
            return st;
        if (srcLf.source == LayoutSource::SliceChainRoot)
            return LayoutStatus::UnsupportedChain;
    } else if (auto res = dyn_cast<OpResult>(v)) {
        // In-place DPS chain (e.g., extract_slice -> linalg.add -> linalg.mul): inherit the
        // init operand's layout when shapes match.
        if (auto dps = dyn_cast<DestinationStyleOpInterface>(res.getOwner())) {
            if (res.getResultNumber() < dps.getNumDpsInits()) {
                Value init = dps.getDpsInitOperand(res.getResultNumber())->get();
                if (init.getType() == v.getType())
                    return sliceChainLayout(init, out, visited);
            }
        }
        // Loop-like op result (e.g., scf.for): preserve layout only if the loop's
        // tied iter_arg is preserved across iterations and initialized from a compatible layout.
        if (auto loop = dyn_cast<LoopLikeOpInterface>(res.getOwner())) {
            if (OpOperand* init = loop.getTiedLoopInit(res)) {
                BlockArgument arg = loop.getTiedLoopRegionIterArg(init);
                if (!arg)
                    return LayoutStatus::UnsupportedChain;
                OpOperand* yielded = loop.getTiedLoopYieldedValue(arg);
                if (!yielded && !isa<scf::ForallOp>(res.getOwner()))
                    return LayoutStatus::UnsupportedChain;
                if (yielded && !yieldedPreservesIterArg(yielded->get(), arg))
                    return LayoutStatus::UnsupportedChain;
                return sliceChainLayout(init->get(), out, visited);
            }
        }
        // scf.if: agree on strides across both branches, else fail closed as UnsupportedChain.
        if (auto ifOp = dyn_cast<scf::IfOp>(res.getOwner())) {
            if (ifOp.getElseRegion().empty())
                return LayoutStatus::UnsupportedChain;
            auto thenYield = dyn_cast<scf::YieldOp>(ifOp.thenBlock()->getTerminator());
            auto elseYield = dyn_cast<scf::YieldOp>(ifOp.elseBlock()->getTerminator());
            unsigned idx = res.getResultNumber();
            if (!thenYield || !elseYield || idx >= thenYield.getNumOperands() || idx >= elseYield.getNumOperands())
                return LayoutStatus::UnsupportedChain;
            LayoutFactor thenLf, elseLf;
            auto thenVis = visited, elseVis = visited;
            LayoutStatus stT = sliceChainLayout(thenYield.getOperand(idx), thenLf, thenVis);
            LayoutStatus stE = sliceChainLayout(elseYield.getOperand(idx), elseLf, elseVis);
            if (stT != LayoutStatus::Ok) return stT;
            if (stE != LayoutStatus::Ok) return stE;
            if (thenLf.strides != elseLf.strides)
                return LayoutStatus::UnsupportedChain;
            out = thenLf;
            if (elseLf.source == LayoutSource::SliceChainRoot) {
                out.source = LayoutSource::SliceChainRoot;
                out.depth = std::max(thenLf.depth, elseLf.depth);
            }
            return LayoutStatus::Ok;
        }
    }

    // Trace loop-carried region iter_args (scf.for iter_args / scf.forall shared_outs) back to
    // their tied loop init so already-sliced tensors passed into loops do not silently reset to
    // dense operand-shape strides.
    if (auto arg = dyn_cast<BlockArgument>(v)) {
        Operation* owner = arg.getOwner() ? arg.getOwner()->getParentOp() : nullptr;
        if (auto loop = dyn_cast_or_null<LoopLikeOpInterface>(owner)) {
            if (OpOperand* init = loop.getTiedLoopInit(arg)) {
                OpOperand* yielded = loop.getTiedLoopYieldedValue(arg);
                // scf.forall shared_outs uses parallel_insert_slice (yielded == nullptr);
                // scf.for iter_args carries an explicit scf.yield operand.
                if (!yielded && !isa<scf::ForallOp>(owner))
                    return LayoutStatus::UnsupportedChain;
                if (yielded && !yieldedPreservesIterArg(yielded->get(), arg))
                    return LayoutStatus::UnsupportedChain;
                return sliceChainLayout(init->get(), out, visited);
            }
        }
    }

    auto shaped = dyn_cast<ShapedType>(v.getType());
    if (!shaped || !shaped.hasRank())
        return LayoutStatus::DynamicShape;
    auto strides = rowMajorStrides(shaped.getShape());
    if (!strides)
        return LayoutStatus::DynamicShape;
    out.strides = *strides;
    out.rootShape.assign(shaped.getShape().begin(), shaped.getShape().end());
    out.depth = 0;
    out.source = LayoutSource::OperandShape;
    return LayoutStatus::Ok;
}

static std::string printMap(AffineMap m) {
    std::string s;
    llvm::raw_string_ostream os(s);
    m.print(os);
    return os.str();
}

static std::string printOffsetExpr(ArrayRef<int64_t> coeffs) {
    std::string s;
    llvm::raw_string_ostream os(s);
    bool first = true;
    for (size_t j = 0; j < coeffs.size(); ++j) {
        int64_t c = coeffs[j];
        if (c == 0)
            continue;
        if (!first)
            os << " + ";
        os << c << "*d" << j;
        first = false;
    }
    if (first)
        os << "0";
    return os.str();
}

static std::string operandTag(Operation* op, unsigned idx) {
    auto arr = op->getAttrOfType<ArrayAttr>("operand_tags");
    if (!arr || idx >= arr.size())
        return {};
    if (auto s = dyn_cast<StringAttr>(arr[idx]))
        return s.getValue().str();
    return {};
}

OpSnapshot analyzeLinalgOp(mlir::linalg::LinalgOp op, const AnalysisOptions& opts) {
    OpSnapshot snap;
    snap.opName = op->getName().getStringRef().str();
    {
        llvm::raw_string_ostream os(snap.loc);
        op->getLoc().print(os);
    }

    snap.numLoops = op.getNumLoops();
    // Linalg's iteration domain is outermost to innermost
    snap.innermostDim = snap.numLoops == 0 ? 0 : snap.numLoops - 1;

    SmallVector<utils::IteratorType> its = op.getIteratorTypesArray();
    for (auto it : its)
        snap.iteratorTypes.push_back(utils::stringifyIteratorType(it).str());
    if (!its.empty())
        snap.innermostIsReduction = its.back() == utils::IteratorType::reduction;

    int64_t numInputs = op.getNumDpsInputs();

    for (OpOperand& opOperand : op->getOpOperands()) {
        OperandRecord rec;
        rec.operandNumber = opOperand.getOperandNumber();
        rec.role = static_cast<int64_t>(rec.operandNumber) < numInputs ? "ins" : "outs";
        rec.tag = operandTag(op.getOperation(), rec.operandNumber);

        auto shaped = dyn_cast<ShapedType>(opOperand.get().getType());
        if (!shaped) {
            // Scalar operand (e.g., linalg.fill value) has no memory layout.
            rec.verdict = Verdict::Scalar;
            rec.indexingMap = printMap(op.getMatchingIndexingMap(&opOperand));
            snap.operands.push_back(std::move(rec));
            continue;
        }
        if (!shaped.hasRank()) {
            rec.verdict = Verdict::UnsupportedDynamicShape;
            rec.indexingMap = printMap(op.getMatchingIndexingMap(&opOperand));
            snap.operands.push_back(std::move(rec));
            continue;
        }
        rec.shape.assign(shaped.getShape().begin(), shaped.getShape().end());

        AffineMap phi = op.getMatchingIndexingMap(&opOperand);
        rec.indexingMap = printMap(phi);

        if (opts.followSliceChain) {
            LayoutFactor lf;
            llvm::SmallDenseSet<Value, 8> visited;
            LayoutStatus st = sliceChainLayout(opOperand.get(), lf, visited);
            if (st == LayoutStatus::DynamicShape) {
                rec.verdict = Verdict::UnsupportedDynamicShape;
                snap.operands.push_back(std::move(rec));
                continue;
            }
            if (st == LayoutStatus::UnsupportedChain ||
                lf.strides.size() != static_cast<size_t>(shaped.getRank())) {
                rec.verdict = Verdict::UnsupportedSliceChain;
                snap.operands.push_back(std::move(rec));
                continue;
            }
            rec.assumedStrides = lf.strides;
            rec.rootShape = lf.rootShape;
            rec.chainDepth = lf.depth;
            rec.layoutSource = lf.source;
        } else {
            // assumed layout over operand's shape
            auto strides = rowMajorStrides(shaped.getShape());
            if (!strides) {
                rec.verdict = Verdict::UnsupportedDynamicShape;
                snap.operands.push_back(std::move(rec));
                continue;
            }
            rec.assumedStrides = *strides;
            rec.rootShape = rec.shape;
        }

        if (!phi.isProjectedPermutation(true)) {
            rec.verdict = Verdict::UnsupportedMap;
            snap.operands.push_back(std::move(rec));
            continue;
        }

        std::vector<int64_t> coeffs(phi.getNumDims(), 0);
        bool ok = true;
        for (unsigned i = 0, e = phi.getNumResults(); i != e; ++i) {
            AffineExpr r = phi.getResult(i);
            if (auto dim = dyn_cast<AffineDimExpr>(r)) {
                int64_t sum = 0;
                if (__builtin_add_overflow(coeffs[dim.getPosition()], rec.assumedStrides[i], &sum)) {
                    ok = false;
                    break;
                }
                coeffs[dim.getPosition()] = sum;
            } else if (auto cst = dyn_cast<AffineConstantExpr>(r)) {
                // constant result contributes to offset
                (void)cst;
            } else {
                ok = false;
                break;
            }
        }
        if (!ok) {
            rec.verdict = Verdict::UnsupportedMap;
            snap.operands.push_back(std::move(rec));
            continue;
        }

        rec.iterationCoeffs = coeffs;
        rec.offsetExpr = printOffsetExpr(coeffs);
        rec.innermostCoeff = snap.innermostDim < coeffs.size() ? coeffs[snap.innermostDim] : 0;

        if (rec.innermostCoeff == 1)
            rec.verdict = Verdict::Contiguous;
        else if (rec.innermostCoeff == 0)
            rec.verdict = Verdict::Invariant;
        else
            rec.verdict = Verdict::NonContiguous;

        snap.operands.push_back(std::move(rec));
    }

    snap.soda = computeSodaBaseline(op);
    return snap;
}

OpSnapshot analyzeLinalgOp(mlir::linalg::LinalgOp op, AssumedLayout assumedLayout) {
    AnalysisOptions opts;
    opts.assumedLayout = assumedLayout;
    opts.followSliceChain = false;
    return analyzeLinalgOp(op, opts);
}

} // namespace attribution
