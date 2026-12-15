// ContiguityAnalysis.h

#ifndef CONTIGUITYANALYSIS_H
#define CONTIGUITYANALYSIS_H

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/Pass/Pass.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace attribution {


enum class AssumedLayout {
    RowMajorIdentity,
};

/// Per-operand contiguity verdict
enum class Verdict {
    /// coeff of innermost iteration dim in composed offset == 1
    Contiguous,
    /// coeff == 0. Operand does not move as innermost loop advances
    Invariant,
    /// coeff is static value != 0 or 1
    NonContiguous,
    /// non-shaped scalar operand (register/broadcast; no memory layout)
    Scalar,
    /// indexing map is not a projected permutation; composed offset not plain linear form
    UnsupportedMap,
    /// operand shape has dynamic extent; assumed layout's strides not statically computable
    UnsupportedDynamicShape,
    /// operand's def-chain contains something that slice-geometry composition does not model
    UnsupportedSliceChain,
};

enum class LayoutSource {
    /// Assumed layout applied to the operand's own shape
    OperandShape,
    /// assumed layout applied to root of tensor.extract_slice chain,
    /// composed with each slice's strides
    SliceChainRoot,
};

struct AnalysisOptions {
    AssumedLayout assumedLayout = AssumedLayout::RowMajorIdentity;
    bool followSliceChain = false;
};

const char* toString(Verdict v);
const char* toString(AssumedLayout l);
const char* toString(LayoutSource s);

struct OperandRecord {
    unsigned operandNumber = 0;
    std::string role;
    std::string tag;
    std::vector<int64_t> shape;
    std::string indexingMap;
    std::vector<int64_t> assumedStrides;
    LayoutSource layoutSource = LayoutSource::OperandShape;
    std::vector<int64_t> rootShape;
    unsigned chainDepth = 0;
    std::vector<int64_t> iterationCoeffs;
    std::string offsetExpr;
    int64_t innermostCoeff = 0;
    Verdict verdict = Verdict::UnsupportedMap;
};

/// op-count intensity = loops x iterations x innermost arithmetic ops
struct SodaBaseline {
    unsigned numLoops = 0;
    std::vector<int64_t> loopExtents;
    unsigned innermostArithOps = 0;
    std::vector<std::string> countedOps;
    std::optional<int64_t> intensity;
};

struct OpSnapshot {
    std::string opName;
    std::string loc;
    std::vector<std::string> iteratorTypes;
    unsigned numLoops = 0;
    unsigned innermostDim = 0;
    bool innermostIsReduction = false;
    std::vector<OperandRecord> operands;
    SodaBaseline soda;
};

struct ModuleSnapshot {
    AssumedLayout assumedLayout = AssumedLayout::RowMajorIdentity;
    bool followSliceChain = false;
    std::string inputPath;
    std::vector<OpSnapshot> ops;
};

/// True if op sits inside a transform-dialect op (embedded transform script).
bool insideTransformScript(mlir::Operation* op);

OpSnapshot analyzeLinalgOp(mlir::linalg::LinalgOp op, const AnalysisOptions& opts);
OpSnapshot analyzeLinalgOp(mlir::linalg::LinalgOp op, AssumedLayout assumedLayout);

SodaBaseline computeSodaBaseline(mlir::linalg::LinalgOp op);

mlir::LogicalResult emitSnapshot(const ModuleSnapshot& snap, llvm::StringRef path);

std::unique_ptr<mlir::Pass> createContiguitySnapshotPass();
void registerAttributionPasses();

} //namespace attribution

#endif // CONTIGUITYANALYSIS_H