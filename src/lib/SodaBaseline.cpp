// SodaBaseline.cpp

// Agostini et al., "An MLIR-based Compiler Flow for System-Level Design and
// Hardware Acceleration", ICCAD 2022, section 3.1.
// Counts non-constant arith.* operations inside the Linalg op body and multiplies
// by the op's static loop-range product (op-local in prediction-opt; enclosing-loop
// weighted in attrib-opt's ModuleSummary::sodaTotal). math.* ops are excluded by
// design to stay faithful to the ICCAD'22 arith op-count formula.

#include "ContiguityAnalysis.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinTypes.h"

using namespace mlir;
using namespace mlir::linalg;

namespace attribution {

static bool isCountedArithOp(Operation* op) {
    StringRef dialect = op->getName().getDialectNamespace();
    if (dialect != arith::ArithDialect::getDialectNamespace())
        return false;
    return !isa<arith::ConstantOp>(op);
}

SodaBaseline computeSodaBaseline(LinalgOp op) {
    SodaBaseline baseline;

    // loops and iterations
    baseline.numLoops = op.getNumLoops();
    SmallVector<int64_t> ranges = op.getStaticLoopRanges();
    baseline.loopExtents.assign(ranges.begin(), ranges.end());

    // arithmetic ops in innermost loop body (walking nested regions if present)
    if (Block* body = op.getBlock()) {
        body->walk([&](Operation* inner) {
            if (isCountedArithOp(inner)) {
                ++baseline.innermostArithOps;
                baseline.countedOps.push_back(inner->getName().getStringRef().str());
            }
        });
    }

    bool anyDynamic = false;
    for (int64_t e : baseline.loopExtents)
        if (ShapedType::isDynamic(e))
            anyDynamic = true;

    if (!anyDynamic) {
        int64_t product = 1;
        bool overflow = false;
        for (int64_t e : baseline.loopExtents) {
            if (__builtin_mul_overflow(product, e, &product)) {
                overflow = true;
                break;
            }
        }
        int64_t intensity = 0;
        if (!overflow &&
            !__builtin_mul_overflow(static_cast<int64_t>(baseline.innermostArithOps), product, &intensity)) {
            baseline.intensity = intensity;
        }
    }

    return baseline;
}

} // namespace attribution
