// ModuleSummary.cpp

#include "ModuleSummary.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "llvm/ADT/DenseSet.h"
#include <limits>

using namespace mlir;
using namespace mlir::linalg;

namespace attribution {

const char* moduleSummaryDefinition() {
    return "noncontig_volume = sum over linalg-on-tensors ops of "
        "weight(op) * #operands classified non-contiguous by analysis; "
        "weight(op) = static iteration volume * static trip counts of "
        "enclosing loops (scf.if branches counted as always executed). "
        "Ops with non-static weight are excluded and counted in "
        "unsupported_ops. linalg.pack/unpack are counted in relayout_ops.";
}

const char* intermediateFootprintDefinition() {
    return "intermediate_bytes = sum of static byte sizes of results of "
        "linalg-on-tensors ops, linalg.pack/unpack, tensor.pad, and "
        "internally-initialized producer loops that another op reads "
        "(followed through extract_slice/expand_shape/collapse_shape/cast "
        "and scf.if/scf.execute_region yields; DPS writes into slices of a "
        "hoisted tensor.empty charge the backing tensor.empty once); "
        "uses as an output (function ReturnLike terminator, insert_slice/"
        "parallel_insert_slice source), metadata query (tensor.dim/rank), "
        "or continuation (DPS init, loop init/shared_outs, insert dest) are "
        "not reads. Not weighted by enclosing loops: a footprint, not a "
        "volume. Non-static shapes are counted in intermediate_unsupported.";
}

static bool mulChecked(int64_t a, int64_t b, int64_t& out) {
    return !__builtin_mul_overflow(a, b, &out);
}

static void addSaturating(int64_t& dst, int64_t delta, bool& overflowed) {
    int64_t sum = 0;
    if (!__builtin_add_overflow(dst, delta, &sum)) {
        dst = sum;
        return;
    }
    overflowed = true;
    dst = (delta >= 0) ? std::numeric_limits<int64_t>::max()
                       : std::numeric_limits<int64_t>::min();
}

// Intermediate footprint (classification rationale documented in ModuleSummary.h)

static bool isViewLike(Operation* op) {
    return isa<tensor::ExtractSliceOp, tensor::ExpandShapeOp,
        tensor::CollapseShapeOp, tensor::CastOp>(op);
}

static bool readsAsIntermediate(OpOperand& use, llvm::SmallDenseSet<Value, 8>& visited) {
    Operation* user = use.getOwner();
    if (user->hasTrait<OpTrait::ReturnLike>()) {
        Operation* parent = user->getParentOp();
        if (isa_and_nonnull<FunctionOpInterface>(parent))
            return false;
        // scf.yield out of scf.if / scf.execute_region passes the tensor to the enclosing result.
        if (isa_and_nonnull<scf::IfOp, scf::ExecuteRegionOp>(parent)) {
            unsigned idx = use.getOperandNumber();
            if (idx < parent->getNumResults()) {
                Value res = parent->getResult(idx);
                if (!visited.insert(res).second)
                    return false;
                for (OpOperand& u : res.getUses())
                    if (readsAsIntermediate(u, visited))
                        return true;
            }
        }
        return false;
    }
    if (isa<tensor::DimOp, tensor::RankOp>(user))
        return false;
    if (isa<tensor::InsertSliceOp, tensor::ParallelInsertSliceOp>(user))
        return false;
    if (auto dps = dyn_cast<DestinationStyleOpInterface>(user))
        if (dps.isDpsInit(&use))
            return false;
    if (auto loop = dyn_cast<LoopLikeOpInterface>(user))
        for (OpOperand& init : loop.getInitsMutable())
            if (&init == &use)
                return false; // continuation
    if (isViewLike(user)) {
        Value res = user->getResult(0);
        if (!visited.insert(res).second)
            return false;
        for (OpOperand& u : res.getUses())
            if (readsAsIntermediate(u, visited))
                return true;
        return false;
    }
    return true;
}

static bool hasIntermediateRead(Value v) {
    llvm::SmallDenseSet<Value, 8> visited;
    visited.insert(v);
    return llvm::any_of(v.getUses(), [&](OpOperand& u) {
        return readsAsIntermediate(u, visited);
    });
}

// True if a loop's tied init value originates from an internal buffer allocation
// (tensor.empty / linalg.fill) rather than a function argument or an outer loop's iter_arg.
static bool isInternalLoopBufferInit(Value init) {
    llvm::SmallDenseSet<Value, 8> visited;
    Value cur = init;
    while (visited.insert(cur).second) {
        Operation* def = cur.getDefiningOp();
        if (!def)
            return false;  // Function argument or outer loop BlockArgument
        if (isa<tensor::EmptyOp, linalg::FillOp>(def))
            return true;
        if (auto cast = dyn_cast<tensor::CastOp>(def)) {
            cur = cast.getSource();
            continue;
        }
        return false;
    }
    return false;
}

static std::optional<int64_t> staticBytes(Type t) {
    auto rt = dyn_cast<RankedTensorType>(t);
    if (!rt || !rt.hasStaticShape() || !rt.getElementType().isIntOrFloat())
        return std::nullopt;
    int64_t elemBytes = (rt.getElementType().getIntOrFloatBitWidth() + 7) / 8;
    int64_t bytes = 0;
    if (!mulChecked(rt.getNumElements(), elemBytes, bytes))
        return std::nullopt;

    return bytes;
}

// If a DPS result writes into an extract_slice of a larger hoisted tensor.empty,
// return that backing tensor.empty Value so we charge its true allocation size once.
static Value backingHoistedEmpty(Operation* op, OpResult r) {
    auto dps = dyn_cast<DestinationStyleOpInterface>(op);
    if (!dps || r.getResultNumber() >= dps.getNumDpsInits())
        return Value();
    Value cur = dps.getDpsInitOperand(r.getResultNumber())->get();
    bool sawSlice = false;
    llvm::SmallDenseSet<Value, 8> visited;
    while (visited.insert(cur).second) {
        if (auto sl = cur.getDefiningOp<tensor::ExtractSliceOp>()) {
            sawSlice = true;
            cur = sl.getSource();
            continue;
        }
        if (auto cast = cur.getDefiningOp<tensor::CastOp>()) {
            cur = cast.getSource();
            continue;
        }
        if (auto fill = cur.getDefiningOp<linalg::FillOp>()) {
            if (fill.getNumDpsInits() > 0) {
                cur = fill.getDpsInitOperand(0)->get();
                continue;
            }
        }
        if (sawSlice && cur.getDefiningOp<tensor::EmptyOp>())
            return cur;
        return Value();
    }
    return Value();
}

static void recordIntermediateResult(Operation* op, OpResult r, Type effectiveType,
                                     ModuleSummary& sum) {
    IntermediateRecord rec;
    rec.opName = op->getName().getStringRef().str();
    {
        llvm::raw_string_ostream os(rec.loc);
        op->getLoc().print(os);
    }
    rec.resultNumber = r.getResultNumber();
    rec.bytes = staticBytes(effectiveType);
    int64_t nextIntermediate = 0;
    if (rec.bytes && !__builtin_add_overflow(sum.intermediateBytes, *rec.bytes, &nextIntermediate)) {
        sum.intermediateBytes = nextIntermediate;
        sum.maxIntermediateBytes = std::max(sum.maxIntermediateBytes, *rec.bytes);
    } else {
        if (rec.bytes)
            sum.volumeOverflow = true;
        rec.bytes = std::nullopt;
        ++sum.intermediateUnsupported;
    }
    sum.intermediates.push_back(std::move(rec));
}

static void accountIntermediates(Operation* op, ModuleSummary& sum,
                                 llvm::SmallDenseSet<Value, 8>& chargedEmpties) {
    for (OpResult r : op->getResults()) {
        if (!isa<TensorType>(r.getType()))
            continue;
        if (!hasIntermediateRead(r))
            continue;
        if (Value hoisted = backingHoistedEmpty(op, r)) {
            if (!chargedEmpties.insert(hoisted).second)
                continue; // Already charged this hoisted backing tensor.empty.
            recordIntermediateResult(op, r, hoisted.getType(), sum);
        } else {
            recordIntermediateResult(op, r, r.getType(), sum);
        }
    }
}

static void accountLoopIntermediates(LoopLikeOpInterface loop, ModuleSummary& sum) {
    Operation* op = loop.getOperation();
    for (OpResult r : op->getResults()) {
        if (!isa<TensorType>(r.getType()))
            continue;
        OpOperand* init = loop.getTiedLoopInit(r);
        if (!init || !isInternalLoopBufferInit(init->get()))
            continue;
        if (!hasIntermediateRead(r))
            continue;
        recordIntermediateResult(op, r, r.getType(), sum);
    }
}

/// Static trip count of one enclosing op, or
/// nullopt if it is a loop whose trip count is not static.
/// Non-loop region ops return 1 (pass-through).
static std::optional<int64_t> tripCountOf(Operation* parent,
                                          std::string& reason) {
    if (auto forall = dyn_cast<scf::ForallOp>(parent)) {
        int64_t trips = 1;
        auto lbs = forall.getMixedLowerBound();
        auto ubs = forall.getMixedUpperBound();
        auto steps = forall.getMixedStep();
        for (unsigned i = 0, e = lbs.size(); i != e; ++i) {
            auto lb = getConstantIntValue(lbs[i]);
            auto ub = getConstantIntValue(ubs[i]);
            auto st = getConstantIntValue(steps[i]);
            if (!lb || !ub || !st || *st <= 0) {
                reason = "scf.forall with non-static bounds";
                return std::nullopt;
            }
            int64_t n = 0;
            if (*ub > *lb) {
                // Overflow-safe ceil((ub - lb) / st): 1 + (ub - lb - 1) / st using __int128.
                __int128 diff = static_cast<__int128>(*ub) - static_cast<__int128>(*lb);
                __int128 ceilDiv = (diff + static_cast<__int128>(*st) - 1) / static_cast<__int128>(*st);
                if (ceilDiv > std::numeric_limits<int64_t>::max()) {
                    reason = "overflow";
                    return std::nullopt;
                }
                n = static_cast<int64_t>(ceilDiv);
            }
            if (!mulChecked(trips, n, trips)) {
                reason = "overflow";
                return std::nullopt;
            }
        }
        return trips;
    }
    if (auto loop = dyn_cast<LoopLikeOpInterface>(parent)) {
        if (std::optional<llvm::APInt> tc = loop.getStaticTripCount()) {
            if (tc->getActiveBits() > 63) {
                reason = "overflow";
                return std::nullopt;
            }
            return static_cast<int64_t>(tc->getZExtValue());
        }
        reason = (parent->getName().getStringRef() + " with non-static trip count").str();
        return std::nullopt;
    }
    return 1;
}

std::optional<int64_t> staticOpWeight(mlir::linalg::LinalgOp op, bool ignoreEnclosingLoops) {
    int64_t vol = 1;
    for (int64_t r : op.getStaticLoopRanges()) {
        if (ShapedType::isDynamic(r) || !mulChecked(vol, r, vol))
            return std::nullopt;
    }
    int64_t weight = vol;
    std::string reason;
    for (Operation* parent = op->getParentOp(); parent; parent = parent->getParentOp()) {
        if (isa<FunctionOpInterface>(parent) || ignoreEnclosingLoops)
            break;
        std::optional<int64_t> trips = tripCountOf(parent, reason);
        if (!trips || !mulChecked(weight, *trips, weight))
            return std::nullopt;
    }
    return weight;
}

ModuleSummary summarizeModule(Operation* root, const AnalysisOptions& opts,
                              bool ignoreEnclosingLoops) {
    ModuleSummary sum;
    sum.opts = opts;
    llvm::SmallDenseSet<Value, 8> chargedEmpties;

    root->walk([&](Operation* op) {
        if (insideTransformScript(op))
            return;

        StringRef name = op->getName().getStringRef();
        if (name == "linalg.pack" || name == "linalg.unpack") {
            ++sum.relayoutOps;
            accountIntermediates(op, sum, chargedEmpties);
            return;
        }
        if (isa<tensor::PadOp>(op)) {
            accountIntermediates(op, sum, chargedEmpties);
            return;
        }
        if (auto loop = dyn_cast<LoopLikeOpInterface>(op)) {
            accountLoopIntermediates(loop, sum);
            return;
        }
        auto linalgOp = dyn_cast<LinalgOp>(op);
        if (!linalgOp)
            return;
        if (!linalgOp.hasPureTensorSemantics()) {
            ++sum.linalgNonTensorOpsSkipped;
            return;
        }

        // footprint only needs result types
        accountIntermediates(op, sum, chargedEmpties);

        OpSummary opSum;
        opSum.snap = analyzeLinalgOp(linalgOp, opts);

        // Iteration volume
        int64_t vol = 1;
        bool ok = true;
        for (int64_t r : linalgOp.getStaticLoopRanges()) {
            if (ShapedType::isDynamic(r)) {
                opSum.unsupportedReason = "dynamic iteration domain";
                ok = false;
                break;
            }
            if (!mulChecked(vol, r, vol)) {
                opSum.unsupportedReason = "overflow";
                ok = false;
                break;
            }
        }
        if (ok)
            opSum.iterationVolume = vol;

        // Enclosing loops, innermost first, up to enclosing function
        int64_t weight = vol;
        for (Operation* theOp = op->getParentOp(); ok && theOp; theOp = theOp->getParentOp()) {
            if (isa<FunctionOpInterface>(theOp) || ignoreEnclosingLoops)
                break;
            std::optional<int64_t> trips = tripCountOf(theOp, opSum.unsupportedReason);
            if (!trips) {
                ok = false;
                break;
            }
            if (isa<LoopLikeOpInterface>(theOp))
                opSum.enclosingTrips.push_back(*trips);
            if (!mulChecked(weight, *trips, weight)) {
                opSum.unsupportedReason = "overflow";
                ok = false;
            }
        }

        if (!ok) {
            ++sum.unsupportedOps;
            sum.ops.push_back(std::move(opSum));
            return;
        }
        opSum.weight = weight;
        ++sum.linalgTensorOps;

        for (const OperandRecord& randRec : opSum.snap.operands) {
            switch (randRec.verdict) {
            case Verdict::NonContiguous:
                addSaturating(sum.noncontigVolume, weight, sum.volumeOverflow);
                break;
            case Verdict::Contiguous:
                addSaturating(sum.contigVolume, weight, sum.volumeOverflow);
                break;
            case Verdict::Invariant:
                addSaturating(sum.invariantVolume, weight, sum.volumeOverflow);
                break;
            case Verdict::Scalar:
                // Register broadcast, not a memory-layout operand or analysis failure.
                break;
            default:
                ++sum.unsupportedOperands;
                break;
            }
        }
        int64_t soda = 0;
        if (mulChecked(static_cast<int64_t>(opSum.snap.soda.innermostArithOps), weight, soda))
            addSaturating(sum.sodaTotal, soda, sum.volumeOverflow);
        else if (opSum.snap.soda.innermostArithOps > 0) {
            sum.volumeOverflow = true;
            sum.sodaTotal = std::numeric_limits<int64_t>::max();
        }

        sum.ops.push_back(std::move(opSum));
    });

    return sum;
}

llvm::json::Object toJson(const ModuleSummary& s, bool includeOps) {
    llvm::json::Object o{
        {"noncontig_volume", s.noncontigVolume},
        {"contig_volume", s.contigVolume},
        {"invariant_volume", s.invariantVolume},
        {"unsupported_operands", s.unsupportedOperands},
        {"unsupported_ops", s.unsupportedOps},
        {"linalg_tensor_ops", s.linalgTensorOps},
        {"linalg_non_tensor_ops_skipped", s.linalgNonTensorOpsSkipped},
        {"relayout_ops", s.relayoutOps},
        {"soda_total", s.sodaTotal},
        {"intermediate_bytes", s.intermediateBytes},
        {"max_intermediate_bytes", s.maxIntermediateBytes},
        {"intermediate_unsupported", s.intermediateUnsupported},
        {"volume_overflow", s.volumeOverflow},
    };
    if (!includeOps)
        return o;
    llvm::json::Array inter;
    for (const IntermediateRecord& r : s.intermediates)
        inter.push_back(llvm::json::Object{
            {"op", r.opName},
            {"loc", r.loc},
            {"result", static_cast<int64_t>(r.resultNumber)},
            {"bytes", r.bytes ? llvm::json::Value(*r.bytes)
                              : llvm::json::Value(nullptr)},
        });
    o["intermediates"] = std::move(inter);
    llvm::json::Array ops;
    for (const OpSummary& opSum : s.ops) {
        llvm::json::Array verdicts;
        for (const OperandRecord& randRec : opSum.snap.operands)
            verdicts.push_back(llvm::json::Object{
                {"operand", static_cast<int64_t>(randRec.operandNumber)},
                {"innermost_coeff", randRec.innermostCoeff},
                {"verdict", toString(randRec.verdict)},
                {"layout_source", toString(randRec.layoutSource)},
            });
        llvm::json::Array trips;
        for (int64_t trip : opSum.enclosingTrips)
            trips.push_back(trip);
        llvm::json::Object j{
            {"op", opSum.snap.opName},
            {"loc", opSum.snap.loc},
            {"enclosing_trips", std::move(trips)},
            {"operands", std::move(verdicts)},
        };
        j["iteration_volume"] = opSum.iterationVolume
                                    ? llvm::json::Value(*opSum.iterationVolume)
                                    : llvm::json::Value(nullptr);
        j["weight"] = opSum.weight ? llvm::json::Value(*opSum.weight)
                                   : llvm::json::Value(nullptr);
        if (!opSum.unsupportedReason.empty())
            j["unsupported_reason"] = opSum.unsupportedReason;
        ops.push_back(std::move(j));
    }
    o["ops"] = std::move(ops);
    return o;
}

} // namespace attribution
