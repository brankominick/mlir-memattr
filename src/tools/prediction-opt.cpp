// prediction-opt.cpp 

#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/InitAllDialects.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include "ContiguityAnalysis.h"

// Inspect option flags (not positional input paths or output file paths) so a directory
// named e.g. /tmp/bufferize_test/ is not falsely rejected while any bufferization pass or
// pipeline flag still fails closed.
static bool mentionsBufferization(int argc, char** argv) {
    bool skipNextPath = false;
    bool checkNextPipeline = false;
    for (int i = 1; i < argc; ++i) {
        llvm::StringRef arg(argv[i]);
        if (checkNextPipeline) {
            checkNextPipeline = false;
            if (arg.contains_insensitive("bufferiz"))
                return true;
            continue;
        }
        if (skipNextPath) {
            skipNextPath = false;
            continue;
        }
        if (arg == "-o" || arg == "--output-file") {
            skipNextPath = true;
            continue;
        }
        if (arg == "-pass-pipeline" || arg == "--pass-pipeline") {
            checkNextPipeline = true;
            continue;
        }
        if (!arg.starts_with("-"))
            continue;
        if (arg.starts_with("-o=") || arg.starts_with("--output-file="))
            continue;
        if (arg.starts_with("-contiguity-snapshot") || arg.starts_with("--contiguity-snapshot")) {
            // Only the snapshot-file=<path> value is a filesystem path; check everything else.
            size_t eq = arg.find('=');
            if (eq == llvm::StringRef::npos)
                continue;
            llvm::StringRef opts = arg.substr(eq + 1);
            size_t pos = opts.find("snapshot-file=");
            if (pos != llvm::StringRef::npos) {
                size_t end = opts.find(' ', pos);
                llvm::StringRef before = opts.substr(0, pos);
                llvm::StringRef after = end == llvm::StringRef::npos ? "" : opts.substr(end);
                if (before.contains_insensitive("bufferiz") || after.contains_insensitive("bufferiz"))
                    return true;
                continue;
            }
        }
        if (arg.contains_insensitive("bufferiz"))
            return true;
    }
    return false;
}

int main(int argc, char** argv) {
    if (mentionsBufferization(argc, argv)) {
        llvm::errs() << "prediction-opt: cannot run when an argument mentions bufferization.\n"
                        "Must never share pass with One-Shot Bufferization\n";
        return 1;
    }

    attribution::registerAttributionPasses();

    mlir::DialectRegistry registry;
    mlir::registerAllDialects(registry);

    return mlir::asMainReturnCode(mlir::MlirOptMain(
        argc, argv, "Prediction contiguity-analysis driver (read-only)\n", registry
    ));
}