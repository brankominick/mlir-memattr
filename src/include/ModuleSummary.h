// ModuleSummary.h

#ifndef MODULESUMMARY_H
#define MODULESUMMARY_H

#include "ContiguityAnalysis.h"

#include "mlir/IR/Operation.h"
#include "llvm/Support/JSON.h"

#include <optional>
#include <string>
#include <vector>

namespace attribution {

struct OpSummary {
    OpSnapshot snap;
    std::optional<int64_t> iterationVolume;
    std::vector<int64_t> enclosingTrips;
    std::optional<int64_t> weight;
    std::string unsupportedReason;
};

struct IntermediateRecord {
    std::string opName;
    std::string loc;
    unsigned resultNumber = 0;
    std::optional<int64_t> bytes;
};

struct ModuleSummary {
    AnalysisOptions opts;
    int64_t noncontigVolume = 0;
    int64_t contigVolume = 0;
    int64_t invariantVolume = 0;
    int64_t unsupportedOperands = 0;
    int64_t unsupportedOps = 0;
    int64_t linalgTensorOps = 0;
    int64_t linalgNonTensorOpsSkipped = 0;
    int64_t relayoutOps = 0;
    int64_t sodaTotal = 0;
    bool volumeOverflow = false;
    std::vector<OpSummary> ops;

    // Cumulative static byte footprint of materialized intermediate handoffs across the module
    // (not peak live memory: buffer reuse depends on downstream bufferization/deallocation order).
    // Classification of tensor uses in readsAsIntermediate():
    //   - Function ReturnLike terminator -> not an intermediate (external output)
    //   - scf.yield of scf.if / scf.execute_region -> follow enclosing op result's uses
    //   - tensor.insert_slice / parallel_insert_slice -> tile write into destination; a tiled loop's
    //     overall result is accounted once at loop level if its init is an internal buffer
    //     (tensor.empty / linalg.fill) and the loop result is read downstream
    //   - DestinationStyleOpInterface init / LoopLikeOpInterface init -> continuation, not a read
    //   - tensor.dim / tensor.rank -> metadata query only, not a data read
    //   - View-like ops (extract_slice, expand_shape, collapse_shape, cast) -> recurse on uses
    //   - All other uses -> intermediate data read
    int64_t intermediateBytes = 0;
    int64_t maxIntermediateBytes = 0;
    int64_t intermediateUnsupported = 0;
    std::vector<IntermediateRecord> intermediates;
};

ModuleSummary summarizeModule(mlir::Operation* root, const AnalysisOptions& opts, bool ignoreEnclosingLoops = false);

/// Static iteration volume multiplied by enclosing static loop trip counts, or nullopt if
/// dynamic or overflowing. Works for both tensor- and memref-semantics LinalgOps.
std::optional<int64_t> staticOpWeight(mlir::linalg::LinalgOp op, bool ignoreEnclosingLoops = false);

llvm::json::Object toJson(const ModuleSummary& s, bool includeOps);

const char* moduleSummaryDefinition();

const char* intermediateFootprintDefinition();

} // namespace attribution

#endif // MODULESUMMARY_H