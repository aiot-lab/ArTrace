cmake_minimum_required(VERSION 3.20)

# IMPORTANT: Set compiler and architecture flags BEFORE the project() command.

# Find CUDA compiler automatically
find_program(CMAKE_CUDA_COMPILER nvcc
    PATHS
        $ENV{CUDA_ROOT}/bin
        /usr/local/cuda/bin
        /usr/local/cuda-*/bin
    DOC "CUDA compiler"
)

if(NOT CMAKE_CUDA_COMPILER)
    message(FATAL_ERROR "CUDA compiler (nvcc) not found. Please ensure CUDA is installed.")
endif()

# Compile both the extension and embedded PTX for one GPU architecture. Override
# this from setup.sh (or manually) for GPUs other than Ampere A100.
set(ART_CUDA_ARCHITECTURE "80" CACHE STRING
    "CUDA compute capability without a decimal point (for example 80 or 89)")
set(CMAKE_CUDA_ARCHITECTURES ${ART_CUDA_ARCHITECTURE})

project(art_engine LANGUAGES CXX CUDA)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find CUDA toolkit
find_package(CUDAToolkit REQUIRED)

# Find Python
find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development)

# Find spdlog
include_directories(include/spdlog)

# Find Dr.Jit - try multiple strategies
set(DRJIT_SRC_DIR "" CACHE PATH "Path to Dr.Jit source directory")

# Strategy 1: Use environment variable
if(NOT DRJIT_SRC_DIR AND DEFINED ENV{DRJIT_ROOT})
    set(DRJIT_SRC_DIR $ENV{DRJIT_ROOT})
endif()

# Strategy 2: Look in common relative locations
if(NOT DRJIT_SRC_DIR OR NOT EXISTS ${DRJIT_SRC_DIR})
    find_path(DRJIT_SRC_DIR
        NAMES CMakeLists.txt ext/nanobind
        PATHS 
            ${CMAKE_CURRENT_SOURCE_DIR}/../drjit
            ${CMAKE_CURRENT_SOURCE_DIR}/../../drjit
            ${CMAKE_CURRENT_SOURCE_DIR}/external/drjit
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party/drjit
            ${CMAKE_HOME_DIRECTORY}/drjit
            
        DOC "Path to Dr.Jit source directory"
    )
endif()

# Strategy 3: Check if it's installed as a Python package
if(NOT DRJIT_SRC_DIR OR NOT EXISTS ${DRJIT_SRC_DIR})
    execute_process(
        COMMAND ${Python_EXECUTABLE} -c "import drjit; print(drjit.__path__[0])"
        OUTPUT_VARIABLE DRJIT_PYTHON_PATH
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(DRJIT_PYTHON_PATH)
        get_filename_component(DRJIT_SRC_DIR "${DRJIT_PYTHON_PATH}/../.." ABSOLUTE)
    endif()
endif()

if(NOT DRJIT_SRC_DIR OR NOT EXISTS ${DRJIT_SRC_DIR})
    message(FATAL_ERROR 
        "Dr.Jit source directory not found. Please:\n"
        "  1. Set DRJIT_ROOT environment variable, or\n"
        "  2. Place drjit in a subdirectory, or\n"
        "  3. Specify -DDRJIT_SRC_DIR=/path/to/drjit"
    )
endif()

message(STATUS "Using Dr.Jit from: ${DRJIT_SRC_DIR}")

# Dr.Jit requires nanobind
add_subdirectory(${DRJIT_SRC_DIR}/ext/nanobind ${CMAKE_CURRENT_BINARY_DIR}/nanobind)

# Configure Dr.Jit build options
set(DRJIT_ENABLE_PYTHON ON)
set(DRJIT_ENABLE_CUDA ON)
set(DRJIT_ENABLE_LLVM ON)
set(DRJIT_ENABLE_AUTODIFF ON) 
set(DRJIT_ENABLE_TESTS OFF)


# Add Dr.Jit as a subdirectory
add_subdirectory(${DRJIT_SRC_DIR} ${CMAKE_CURRENT_BINARY_DIR}/drjit)

# Find OptiX
set(OptiX_ROOT "" CACHE PATH "OptiX installation directory")

# Strategy 1: Use environment variable
if(NOT OptiX_ROOT AND DEFINED ENV{OPTIX_ROOT})
    set(OptiX_ROOT $ENV{OPTIX_ROOT})
endif()

# Strategy 2: Look in common installation locations
if(NOT OptiX_ROOT OR NOT EXISTS ${OptiX_ROOT})
    find_path(OptiX_ROOT
        NAMES include/optix.h
        PATHS
            /opt/nvidia/optix
            /usr/local/optix
            $ENV{HOME}/NVIDIA-OptiX-SDK*
            /home/$ENV{USER}/NVIDIA-OptiX-SDK*
        DOC "OptiX installation directory"
    )
endif()

if(NOT OptiX_ROOT OR NOT EXISTS ${OptiX_ROOT})
    message(FATAL_ERROR 
        "OptiX not found. Please:\n"
        "  1. Set OPTIX_ROOT environment variable, or\n"
        "  2. Install OptiX in a standard location, or\n"
        "  3. Specify -DOptiX_ROOT=/path/to/optix"
    )
endif()

# Add OptiX CMake modules to path
list(APPEND CMAKE_MODULE_PATH "${OptiX_ROOT}/SDK/CMake")
find_package(OptiX REQUIRED)

message(STATUS "Using OptiX from: ${OptiX_ROOT}")

# # --- Compile CUDA PTX shaders and embed into a C++ object file ---

# =======================================================
# 1. Setup paths and variables
# =======================================================
set(CUDA_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/raytrace.cu")
set(PTX_OUTPUT  "${CMAKE_CURRENT_BINARY_DIR}/raytrace.ptx")
set(CPP_OUTPUT  "${CMAKE_CURRENT_BINARY_DIR}/ptx_embedded.cpp")

# Variable name to use in the generated C++ file
set(PTX_VAR_NAME "ptx_string")

# =======================================================
# 2. Generate Ptx from CUDA source
# =======================================================
add_custom_command(
    OUTPUT ${PTX_OUTPUT}
    COMMAND ${CMAKE_CUDA_COMPILER}
            --ptx 
            ${CUDA_SOURCE} 
            -o ${PTX_OUTPUT}
            -arch=sm_${ART_CUDA_ARCHITECTURE}
            --use_fast_math 
            -I"${OptiX_ROOT}/include"  
            --std=c++17
    MAIN_DEPENDENCY ${CUDA_SOURCE}
    COMMENT "Compiling CUDA to PTX: ${CUDA_SOURCE}"
)

# =======================================================
# 3. Embed PTX into C++ source using bin2c
# =======================================================
# Locate bin2c tool from CUDA toolkit
find_program(BIN2C_EXE bin2c 
    HINTS ${CUDAToolkit_BIN_DIR} 
    DOC "Path to CUDA bin2c tool"
)

if(NOT BIN2C_EXE)
    message(FATAL_ERROR "bin2c not found. Please check CUDA installation.")
endif()

# Run bin2c to convert PTX to C++ source
# Note: the bin2c tool outputs to stdout by default, so we redirect it to a file
add_custom_command(
    OUTPUT ${CPP_OUTPUT}
    COMMAND ${BIN2C_EXE} 
            --padd 0           # No padding
            --type char        # Output as char array
            --name ${PTX_VAR_NAME}  # Variable name in C++
            ${PTX_OUTPUT} 
            > ${CPP_OUTPUT}
    DEPENDS ${PTX_OUTPUT}
    COMMENT "Embedding PTX content into C++ source"
)

# Mark the file as generated to prevent CMake from complaining about it being missing
set_source_files_properties(${CPP_OUTPUT} PROPERTIES GENERATED TRUE)

add_definitions(-DSPDLOG_ACTIVE_LEVEL=SPDLOG_LEVEL_WARNING)





# Add source files
set(SOURCES
    src/art_engine.cpp
    # src/scene.cpp
    src/renderer.cpp
    src/scene_jit.cpp
    ${CPP_OUTPUT}  # Include the generated C++ file
)

# Create the Python extension module using nanobind.
# The module must share nanobind's "drjit" type domain with drjit-python and
# Mitsuba, otherwise Dr.Jit arrays crossing the C++/Python boundary cannot be
# matched against their already-registered Python types.
nanobind_add_module(art_engine NB_DOMAIN drjit ${SOURCES})

target_compile_definitions(art_engine PRIVATE USING_DRJIT_CORE_OPTIX)


# Link all dependencies to the module
target_link_libraries(art_engine PRIVATE
    Threads::Threads
    drjit
    drjit-core
    drjit-extra
    ${OptiX_LIBRARIES}
    CUDA::cudart 
    # $<TARGET_OBJECTS:ptx_obj>
)

# Add all necessary include directories
target_include_directories(art_engine PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/shaders
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${Python_INCLUDE_DIRS}
    ${OptiX_ROOT}/include
)