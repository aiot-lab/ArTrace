#!/usr/bin/env bash
# Create the Python environment, fetch the matching Dr.Jit source, and build ART.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MITSUBA_VERSION="v3.7.1"
CUSTOM_MITSUBA_ROOT="${MITSUBA_ROOT:-}"
MITSUBA_DIR="${MITSUBA_ROOT:-${ROOT_DIR}/.deps/mitsuba3}"
VENV_DIR="${VENV_DIR:-${ROOT_DIR}/.venv}"
DO_CLEAN=0
RUN_TESTS=1

usage() {
    cat <<'EOF'
Usage: ./setup.sh [options]

Options:
  --clean               Reconfigure and rebuild from an empty build directory
  --skip-tests          Build and import ART without running the gradient tests
  --optix-root PATH     Path to an extracted NVIDIA OptiX SDK
  -h, --help            Show this help

Environment overrides:
  OPTIX_ROOT, MITSUBA_ROOT, VENV_DIR, CUDA_ARCHITECTURE, PYTHON_VERSION,
  BUILD_JOBS
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --clean)
            DO_CLEAN=1
            shift
            ;;
        --skip-tests)
            RUN_TESTS=0
            shift
            ;;
        --optix-root)
            [[ $# -ge 2 ]] || { echo "--optix-root needs a path" >&2; exit 2; }
            OPTIX_ROOT="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

for command in git cmake ninja nvcc bin2c; do
    if ! command -v "${command}" >/dev/null 2>&1; then
        echo "Missing required command: ${command}" >&2
        echo "Install a C++ toolchain, CMake, Ninja, and the CUDA Toolkit, then retry." >&2
        exit 1
    fi
done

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

if [[ -z "${OPTIX_ROOT:-}" || ! -f "${OPTIX_ROOT}/include/optix.h" ]]; then
    cat >&2 <<'EOF'
NVIDIA OptiX SDK was not found.

Download and extract OptiX from:
  https://developer.nvidia.com/designworks/optix/download

Then rerun one of:
  OPTIX_ROOT=/path/to/NVIDIA-OptiX-SDK ./setup.sh
  ./setup.sh --optix-root /path/to/NVIDIA-OptiX-SDK
EOF
    exit 1
fi
export OPTIX_ROOT

if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv..."
    if python3 -m pip --version >/dev/null 2>&1; then
        python3 -m pip install --user uv
    elif command -v curl >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
    else
        echo "Install uv from https://docs.astral.sh/uv/ and retry." >&2
        exit 1
    fi
    export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
fi

cd "${ROOT_DIR}"
echo "Creating the Python ${PYTHON_VERSION:-3.10} environment..."
UV_PROJECT_ENVIRONMENT="${VENV_DIR}" \
    uv sync --frozen --python "${PYTHON_VERSION:-3.10}"

if [[ ! -f "${MITSUBA_DIR}/CMakeLists.txt" ]]; then
    if [[ -e "${MITSUBA_DIR}" ]]; then
        echo "${MITSUBA_DIR} exists but is not a Mitsuba source tree." >&2
        exit 1
    fi
    echo "Fetching Mitsuba ${MITSUBA_VERSION} and its Dr.Jit source..."
    mkdir -p "$(dirname "${MITSUBA_DIR}")"
    git clone --branch "${MITSUBA_VERSION}" --depth 1 --recurse-submodules \
        https://github.com/mitsuba-renderer/mitsuba3.git "${MITSUBA_DIR}"
else
    echo "Using existing Mitsuba source at ${MITSUBA_DIR}"
    git -C "${MITSUBA_DIR}" submodule update --init --recursive
fi

# ART and Mitsuba must use the same source-built Dr.Jit. A PyPI Mitsuba wheel
# carries a separate Dr.Jit type domain, and its arrays cannot cross ART's
# nanobind boundary. Keep the source build small: ART only needs the scalar
# loader and CUDA autodiff variants.
if [[ -z "${CUSTOM_MITSUBA_ROOT}" ]]; then
    "${VENV_DIR}/bin/python" - "${MITSUBA_DIR}" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])
config = (root / "resources" / "mitsuba.conf.template").read_text()
config = config.replace(
    "@INSERT_CONFIGURATIONS_HERE@",
    '"scalar_rgb",\n        "cuda_ad_rgb"',
)
config = config.replace(
    '"python-default": ""',
    '"python-default": "cuda_ad_rgb"',
)
(root / "mitsuba.conf").write_text(config)
PY
else
    echo "Keeping the existing mitsuba.conf under MITSUBA_ROOT."
    echo "It must enable the scalar_rgb and cuda_ad_rgb variants."
fi

if [[ "${DO_CLEAN}" == "1" ]]; then
    rm -rf "${MITSUBA_DIR}/build"
fi
echo "Building Mitsuba and Dr.Jit..."
cmake -S "${MITSUBA_DIR}" -B "${MITSUBA_DIR}/build" -GNinja \
    -DCMAKE_BUILD_TYPE=Release \
    -DPython_EXECUTABLE="${VENV_DIR}/bin/python"
cmake --build "${MITSUBA_DIR}/build" --parallel "${BUILD_JOBS:-$(nproc)}"

site_packages="$("${VENV_DIR}/bin/python" -c \
    'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
printf '%s\n' "${MITSUBA_DIR}/build/python" > \
    "${site_packages}/art-source-mitsuba.pth"
printf '%s\n' "${ROOT_DIR}" > \
    "${site_packages}/arttrace-root.pth"
export PYTHONPATH="${MITSUBA_DIR}/build/python:${ROOT_DIR}:${PYTHONPATH:-}"
export DRJIT_ROOT="${MITSUBA_DIR}/ext/drjit"

if [[ -z "${CUDA_ARCHITECTURE:-}" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        capability="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null || true)"
        capability="${capability%%$'\n'*}"
        CUDA_ARCHITECTURE="${capability//./}"
    fi
    CUDA_ARCHITECTURE="${CUDA_ARCHITECTURE:-80}"
fi
export CUDA_ARCHITECTURE

echo "Building ART for CUDA sm_${CUDA_ARCHITECTURE}..."
if [[ "${DO_CLEAN}" == "1" ]]; then
    PYTHON_EXECUTABLE="${VENV_DIR}/bin/python" ./build.sh clean
else
    PYTHON_EXECUTABLE="${VENV_DIR}/bin/python" ./build.sh
fi

echo "Checking imports..."
"${VENV_DIR}/bin/python" - <<'PY'
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
import drjit as dr
import art_engine

print(f"Mitsuba {mi.__version__}")
print(f"Dr.Jit {dr.__version__}")
print(f"ART extension: {art_engine.__file__}")
PY

if [[ "${RUN_TESTS}" == "1" ]]; then
    echo "Running differentiable and multi-band rendering tests..."
    "${VENV_DIR}/bin/python" -m pytest -q tests/test_differentiable.py tests/test_multiband.py
fi

cat <<EOF

ARTrace is ready.
Activate the environment with:
  source "${VENV_DIR}/bin/activate"

Run the basic forward & multi-band example with:
  python examples/basic_render.py

Run the differentiable material-fitting example with:
  python examples/optimize_materials.py
EOF
