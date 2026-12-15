# mlir memory instrumentation
# Configuration for out-of-tree project
# Matches settings in linked LLVM build 22.1.0

cmake_minimum_required(VERSION 3.20.0)
project(mlir-memattr LANGUAGES CXX C)

set(CMAKE_BUILD_WITH_INSTALL_NAME_DIR ON)
set(CMAKE_CXX_STANDARD 17 CACHE STRING "C++ standard to conform to")

find_package(MLIR REQUIRED CONFIG)

message(STATUS "Using MLIRConfig.cmake in ${MLIR_DIR}")
message(STATUS "Using LLVMConfig.cmake in ${LLVM_DIR}")
message(STATUS "ABI-relevant settings inherited from LLVM build:")
message(STATUS "    LLVM_ENABLE_ASSERTIONS = ${LLVM_ENABLE_ASSERTIONS}")
message(STATUS "    LLVM_ENABLE_RTTI       = ${LLVM_ENABLE_RTTI}")
message(STATUS "    LLVM_ENABLE_EH         = ${LLVM_ENABLE_EH}")
message(STATUS "    CMAKE_CXX_STANDARD     = ${CMAKE_CXX_STANDARD}")

if(NOT LLVM_ENABLE_ASSERTIONS)
    message(FATAL_ERROR "LLVM was built with assertions OFF. Rebuild with assertions on to capture experimental results.")
endif()

set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/lib)
set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

set(INSTRUMENT_SOURCE_DIR ${PROJECT_SOURCE_DIR})
set(INSTRUMENT_BINARY_DIR ${PROJECT_BINARY_DIR})

include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
link_directories(${LLVM_BUILD_LIBRARY_DIR})
add_definitions(${LLVM_DEFINITIONS})

add_mlir_library(AttribOptLib0
    lib/ContiguityAnalysis.cpp
    lib/SodaBaseline.cpp
    lib/EmitSnapshot.cpp
    lib/ModuleSummary.cpp
    
    ADDITIONAL_HEADER_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    
    LINK_LIBS PUBLIC
    MLIRIR
    MLIRPass
    MLIRSupport
    MLIRLinalgDialect
    MLIRArithDialect
    MLIRTensorDialect
    MLIRSCFDialect
    MLIRLoopLikeInterface
    MLIRFunctionInterfaces
    MLIRDestinationStyleOpInterface
)

set(LIBS
    AttribOptLib0
    MLIROptLib
    MLIRRegisterAllDialects
)

add_llvm_executable(prediction-opt tools/prediction-opt.cpp)
llvm_update_compile_flags(prediction-opt)
target_link_libraries(prediction-opt PRIVATE ${LIBS})
mlir_check_all_link_libraries(prediction-opt)

# -----

# Separate iteration for per-pass memory attribution
add_mlir_library(AttribOptLib
    lib/MemoryAttribution.cpp
    
    ADDITIONAL_HEADER_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/include

    LINK_LIBS PUBLIC
    AttribOptLib0
    MLIRIR
    MLIRPass
    MLIRSupport
    MLIRLinalgDialect
    MLIRMemRefDialect
)

set(ATTRIB_LIBS
    AttribOptLib
    MLIROptLib
    MLIRRegisterAllDialects
    MLIRRegisterAllPasses
    MLIRRegisterAllExtensions
)

add_llvm_executable(attrib-opt tools/attrib-opt.cpp)
llvm_update_compile_flags(attrib-opt)
target_link_libraries(attrib-opt PRIVATE ${ATTRIB_LIBS})
mlir_check_all_link_libraries(attrib-opt)

add_subdirectory(tests)
