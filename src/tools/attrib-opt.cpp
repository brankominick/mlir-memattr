// attrib-opt.cpp: mlir-opt with per-pass memory attribution
// e.g. attrib-opt kernel.mlir --pass-pipeline=... --attrib-out=records.jsonl --attrib-probe-pipeline="one-shot-bufferize{...}"

#include "MemoryAttribution.h"

#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/FileUtilities.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/raw_ostream.h"

static llvm::cl::OptionCategory attribCat("attrib-opt");

static llvm::cl::opt<std::string> attribOut(
    "attrib-out", llvm::cl::desc("JSONL output (required)"),
    llvm::cl::init(""), llvm::cl::cat(attribCat)
);

static llvm::cl::opt<std::string> attribProbePipeline(
    "attrib-probe-pipeline",
    llvm::cl::desc("Module-level pipeline run on a clone at every boundary"),
    llvm::cl::init(""), llvm::cl::cat(attribCat)
);

static llvm::cl::opt<bool> attribProbe(
    "attrib-probe",
    llvm::cl::desc("Run attribution probe"),
    llvm::cl::init(true), llvm::cl::cat(attribCat)
);

static llvm::cl::opt<bool> attribFollowSliceChain(
    "attrib-follow-slice-chain",
    llvm::cl::desc("Make static summary follow tensor.extract_slice chains"),
    llvm::cl::init(true), llvm::cl::cat(attribCat)
);

static llvm::cl::opt<std::string> attribFault(
    "attrib-fault",
    llvm::cl::desc("Injected fault for validity tests"),
    llvm::cl::init(""), llvm::cl::Hidden, llvm::cl::cat(attribCat)
);

int main(int argc, char** argv) {
    llvm::InitLLVM y(argc, argv);
    mlir::registerAllPasses();

    mlir::DialectRegistry registry;
    mlir::registerAllDialects(registry);
    mlir::registerAllExtensions(registry);

    auto [inFile, outFile] = mlir::registerAndParseCLIOptions(
        argc, argv, "attrib-opt: mlir-opt with per-pass memory attribution\n", registry
    );

    mlir::MlirOptMainConfig config = mlir::MlirOptMainConfig::createFromCLOptions();

    mlir::MlirOptMainConfig base = config;
    config.setPassPipelineSetupFn([base](mlir::PassManager& pm)-> mlir::LogicalResult {
        if (mlir::failed(base.setupPassPipeline(pm)))
            return mlir::failure();
        mlir::MLIRContext* context = pm.getContext();
        context->disableMultithreading();

        attribution::AttributionConfig attribConfig;
        attribConfig.outPath = attribOut;
        attribConfig.probePipeline = attribProbePipeline;
        attribConfig.probeEnabled = attribProbe;
        attribConfig.fault = attribFault;
        attribConfig.aopts.assumedLayout = attribution::AssumedLayout::RowMajorIdentity;
        attribConfig.aopts.followSliceChain = attribFollowSliceChain;

        std::string error;
        auto inst = attribution::MemoryAttributionInstrumentation::create(
            context, std::move(attribConfig), error
        );
        if (!inst) {
            llvm::errs() << error << "\n";
            return mlir::failure();
        }
        pm.addInstrumentation(std::move(inst));
        return mlir::success();
    });

    std::string errorMessage;
    auto file = mlir::openInputFile(inFile, &errorMessage);
    if (!file) {
        llvm::errs() << errorMessage << "\n";
        return 1;
    }
    auto output = mlir::openOutputFile(outFile, &errorMessage);
    if (!output) {
        llvm::errs() << errorMessage << "\n";
        return 1;
    }
    if (mlir::failed(mlir::MlirOptMain(output->os(), std::move(file), registry, config)))
        return 1;
    output->keep();
    return 0;
}