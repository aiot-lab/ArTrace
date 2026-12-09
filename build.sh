#!/usr/bin/env bash

# Build the art_engine C++/CUDA/OptiX Python extension using CMake and Ninja.
# Usage:
#   ./build.sh           # Incremental build
#   ./build.sh clean     # Remove the build directory and rebuild from scratch

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${ROOT_DIR}/engine/build"
PYTHON_EXECUTABLE="${PYTHON_EXECUTABLE:-${ROOT_DIR}/.venv/bin/python}"
BUILD_TYPE="${BUILD_TYPE:-Release}"
BUILD_JOBS="${BUILD_JOBS:-$(nproc)}"
DRJIT_SOURCE="${DRJIT_ROOT:-${ROOT_DIR}/.deps/mitsuba3/ext/drjit}"

if [[ -z "${CUDA_ARCHITECTURE:-}" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        capability="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null || true)"
        capability="${capability%%$'\n'*}"
        CUDA_ARCHITECTURE="${capability//./}"
    fi
    CUDA_ARCHITECTURE="${CUDA_ARCHITECTURE:-80}"
fi

if [[ -z "${OPTIX_ROOT:-}" ]]; then
    shopt -s nullglob
    for candidate in \
        /opt/nvidia/optix \
        /usr/local/optix \
        "${HOME}"/NVIDIA-OptiX-SDK-*; do
        if [[ -f "${candidate}/include/optix.h" ]]; then
            OPTIX_ROOT="${candidate}"
            break
        fi
    done
    shopt -u nullglob
fi

if [[ "${1:-}" == "clean" ]]; then
    echo "Cleaning build directory..."
    rm -rf "${BUILD_DIR}"
fi

if [[ ! -x "${PYTHON_EXECUTABLE}" ]]; then
    echo "Python environment not found at ${PYTHON_EXECUTABLE}." >&2
    echo "Run ./setup.sh first or set PYTHON_EXECUTABLE." >&2
    exit 1
fi

mkdir -p "${BUILD_DIR}"

cmake -S "${ROOT_DIR}/engine" -B "${BUILD_DIR}" -GNinja \
    -DCMAKE_CXX_FLAGS="-fdiagnostics-color=always" \
    -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="${ROOT_DIR}" \
    -DPython_EXECUTABLE="${PYTHON_EXECUTABLE}" \
    -DDRJIT_SRC_DIR="${DRJIT_SOURCE}" \
    -DOptiX_ROOT="${OPTIX_ROOT:-}" \
    -DART_CUDA_ARCHITECTURE="${CUDA_ARCHITECTURE}" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}"

cmake --build "${BUILD_DIR}" --parallel "${BUILD_JOBS}"
