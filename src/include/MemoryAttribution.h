// MemoryAttribution.h

#ifndef MEMORYATTRIBUTION_H
#define MEMORYATTRIBUTION_H

#include "ContiguityAnalysis.h"
#include "ModuleSummary.h"

#include "mlir/IR/OperationSupport.h"
#include "mlir/Pass/PassInstrumentation.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace attribution {

struct AttributionConfig {
    std::string outPath;
    std::string probePipeline;
    bool probeEnabled = true;
    std::string fault;
    attribution::AnalysisOptions aopts;
};

struct ProbeResult {
    std::string status = "off";
    int64_t numBufferAlloc = 0;
    int64_t numTensorInPlace = 0;
    int64_t numTensorOutOfPlace = 0;
    int64_t layoutIdentity = 0;
    int64_t layoutStaticStrided = 0;
    int64_t layoutDynamic = 0;
    int64_t layoutOther = 0;
    int64_t realizedContigOperands = 0;
    int64_t realizedInvariantOperands = 0;
    int64_t realizedNoncontigOperands = 0;
    int64_t realizedIndeterminateOperands = 0;
    int64_t realizedNoncontigVolume = 0;
    int64_t allocBytes = 0;
    int64_t copyBytes = 0;
    int64_t dynamicAllocs = 0;
    int64_t dynamicCopies = 0;
    std::string diagnostic;
    double ms = 0.0;
};

class MemoryAttributionInstrumentation : public mlir::PassInstrumentation {
public:
    static std::unique_ptr<MemoryAttributionInstrumentation> 
    create(mlir::MLIRContext* ctx, AttributionConfig config, std::string& error);

    ~MemoryAttributionInstrumentation() override;

    void runBeforePass(mlir::Pass* pass, mlir::Operation* op) override;
    void runAfterPass(mlir::Pass* pass, mlir::Operation* op) override;
    void runAfterPassFailed(mlir::Pass* pass, mlir::Operation* op) override;

private:
    struct Snapshot {
        std::optional<mlir::OperationFingerPrint> fingerprint;
        attribution::ModuleSummary summary;
        ProbeResult result;
        bool cacheHit = false;
    };
    struct Frame {
        mlir::Pass* pass;
        mlir::Operation* op;
        std::shared_ptr<Snapshot> before;
    };

    MemoryAttributionInstrumentation(AttributionConfig config, std::unique_ptr<llvm::raw_fd_ostream> out);

    bool isAdaptor(mlir::Pass* pass) const;
    mlir::Operation* measuredRoot(mlir::Operation* op) const;
    std::shared_ptr<Snapshot> snapshot(mlir::Operation* root);
    ProbeResult probe(mlir::Operation* root);
    void writeHeader();
    void writeRecord(llvm::json::Object rec);
    llvm::json::Object passJson(mlir::Pass* pass, mlir::Operation* op) const;

    AttributionConfig config;
    std::unique_ptr<llvm::raw_fd_ostream> out;
    std::vector<Frame> stack;
    std::vector<std::shared_ptr<Snapshot>> cache;
    int64_t seq = 0;
    bool droppedOne = false;
};

} // namespace attribution

#endif // MEMORYATTRIBUTION_H