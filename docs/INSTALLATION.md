# 📦 Installation Guide

This guide covers all requirements, automated and manual build workflows, and troubleshooting steps for building and installing **ArTrace** (`art_engine`).

> 🛠️ Planning to modify the C++/CUDA engine? Check out the **[Developer & Secondary Development Guide](DEVELOPMENT.md)** after completing setup.

---

## 1. System Requirements

ARTrace currently targets **Linux** with an **NVIDIA GPU**.

| Requirement | Minimum / Recommended | Notes |
|---|---|---|
| OS | Linux (x86_64) | Tested on Ubuntu 20.04 / 22.04 / 24.04 |
| GPU | NVIDIA GPU (Volta / Turing / Ampere / Ada / Hopper) | `nvidia-smi` must succeed in the build/run shell |
| Python | 3.10 | Managed automatically by `uv` in `setup.sh` |
| CUDA Toolkit | 11.8+ (12.4 recommended) | Full toolkit required (`nvcc` and `bin2c` on `PATH`) |
| NVIDIA OptiX SDK | 8.0+ | Extracted locally; must contain `include/optix.h` and `SDK/CMake` |
| Build tools | CMake >= 3.20, Ninja, Git, GCC/Clang (C++17) | Standard system packages |
| Disk space | ~10 GB free | For Mitsuba 3 / Dr.Jit source tree and build outputs |

> **Note**: Header-only C++ libraries (`spdlog` and `indicators`) are already vendored inside `engine/include/`, so no external installation is needed for them.

---

## 2. Install Prerequisites

### Ubuntu / Debian Build Tools

```bash
sudo apt update
sudo apt install -y build-essential cmake ninja-build git curl
```

### CUDA Toolkit

Install the full [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) (a display driver alone is not sufficient) and ensure `nvcc` and `bin2c` are on your `PATH`:

```bash
export PATH=/usr/local/cuda/bin:$PATH
which nvcc bin2c
nvcc --version
```

### NVIDIA OptiX SDK

OptiX cannot be downloaded automatically because NVIDIA requires license acceptance:

1. Download the Linux installer (`.sh`) from <https://developer.nvidia.com/designworks/optix/download> (OptiX 8.0.0 or newer).
2. Extract it locally (no root permissions needed):

```bash
chmod +x NVIDIA-OptiX-SDK-8.0.0-linux64-x86_64.sh
./NVIDIA-OptiX-SDK-8.0.0-linux64-x86_64.sh --skip-license --prefix=$HOME/NVIDIA-OptiX-SDK-8.0.0-linux64-x86_64
```

Verify that both `$OPTIX_ROOT/include/optix.h` and `$OPTIX_ROOT/SDK/CMake` exist.

---

## 3. Recommended: One-Command Setup

From the `arttrace` repository root:

```bash
OPTIX_ROOT=$HOME/NVIDIA-OptiX-SDK-8.0.0-linux64-x86_64 ./setup.sh
```

### What `setup.sh` Does

1. Checks required CLI tools (`git`, `cmake`, `ninja`, `nvcc`, `bin2c`) and locates `OPTIX_ROOT`.
2. Installs [`uv`](https://docs.astral.sh/uv/) if not already available.
3. Creates `.venv` (Python 3.10) and installs the locked Python packages from `uv.lock`.
4. Clones Mitsuba `v3.7.1` and its pinned Dr.Jit submodule into `.deps/mitsuba3`.
5. Configures `mitsuba.conf` with minimal variants (`scalar_rgb` and `cuda_ad_rgb`) and builds Mitsuba + Dr.Jit from source.
6. Registers `.deps/mitsuba3/build/python` and the repository root inside `.venv` via `.pth` files.
7. Detects your GPU compute capability via `nvidia-smi` and builds `art_engine` (`art_engine.cpython-310-x86_64-linux-gnu.so`).
8. Verifies `mitsuba`, `drjit`, and `art_engine` imports and runs the differentiable and multi-band regression tests.

> A clean first run typically takes **5–10 minutes** (mostly compiling Mitsuba/Dr.Jit). Subsequent runs reuse the build caches.

### Setup CLI Options & Environment Variables

```bash
./setup.sh --help
./setup.sh --clean                                  # Clean rebuild of Mitsuba and ART
./setup.sh --skip-tests                             # Skip pytest verification at the end
./setup.sh --optix-root /path/to/NVIDIA-OptiX-SDK   # Explicit OptiX path
```

Environment variable overrides:

| Variable | Default | Description |
|---|---|---|
| `OPTIX_ROOT` | Auto-detected (`/opt/nvidia/optix`, `/usr/local/optix`, `~/NVIDIA-OptiX-SDK-*`) | Path to extracted NVIDIA OptiX SDK root |
| `MITSUBA_ROOT` | `./.deps/mitsuba3` | Reuse an existing Mitsuba 3 source checkout (must enable `scalar_rgb` and `cuda_ad_rgb` in `mitsuba.conf`) |
| `CUDA_ARCHITECTURE` | Auto-detected via `nvidia-smi` (fallback `80`) | SM architecture without dot (e.g., `75`, `80`, `86`, `89`, `90`) |
| `PYTHON_VERSION` | `3.10` | Python version for `uv` virtual environment |
| `VENV_DIR` | `./.venv` | Target virtual environment directory |
| `BUILD_JOBS` | `$(nproc)` | Parallel compiler jobs |

#### Common `CUDA_ARCHITECTURE` Values

| GPU Family | Example GPUs | `CUDA_ARCHITECTURE` |
|---|---|---|
| Turing | RTX 2080 Ti, T4 | `75` |
| Ampere (Data Center) | A100, A30 | `80` |
| Ampere (GeForce / Workstation) | RTX 3090, RTX A6000, A40 | `86` |
| Ada Lovelace | RTX 4090, L40, L4 | `89` |
| Hopper | H100, H200 | `90` |

---

## 4. Incremental & Manual Rebuilds

After editing C++ or CUDA source files under `engine/src/`:

```bash
source .venv/bin/activate
./build.sh
```

For a clean rebuild of `art_engine` only (without rebuilding Mitsuba/Dr.Jit):

```bash
./build.sh clean
```

To specify custom dependency paths manually:

```bash
DRJIT_ROOT=/path/to/mitsuba3/ext/drjit \
OPTIX_ROOT=/path/to/NVIDIA-OptiX-SDK \
CUDA_ARCHITECTURE=89 \
PYTHON_EXECUTABLE=$PWD/.venv/bin/python \
./build.sh clean
```

---

## 5. Why Source-Built Dr.Jit / Mitsuba Is Required

`art_engine` compiles its nanobind extension using `NB_DOMAIN drjit` so that `dr.cuda.ad.Float` and `dr.cuda.UInt32` objects can cross the Python/C++ boundary seamlessly and retain their autodiff graph.

**Do not replace** the source-built `mitsuba` / `drjit` packages with PyPI wheels (`pip install mitsuba drjit`). PyPI wheels are compiled against a separate nanobind type domain / ABI, which causes runtime errors such as:

```text
TypeError: set_absorption(): incompatible function arguments
```

Verify that your active Python environment resolves both packages from the source build:

```bash
source .venv/bin/activate
python -c "import drjit, mitsuba, art_engine; print(drjit.__file__); print(mitsuba.__file__); print(art_engine.__file__)"
```

`drjit` and `mitsuba` should point inside `.deps/mitsuba3/build/python` (or your `MITSUBA_ROOT/build/python`).

---

## 6. Verification

```bash
source .venv/bin/activate
python -m pytest -q tests
```

Or run only the core engine + differentiable + multi-band tests:

```bash
python -m pytest -q tests/test_engine.py tests/test_forward_renderer.py tests/test_differentiable.py tests/test_multiband.py
```

---

## 7. Troubleshooting

### OptiX not found
Ensure `$OPTIX_ROOT/include/optix.h` exists and pass the **SDK root** directory, not the `include/` subdirectory.

### `nvcc` or `bin2c` not found
Add your CUDA Toolkit `bin/` directory to `PATH` (e.g. `export PATH=/usr/local/cuda-12.4/bin:$PATH`) and confirm `which nvcc bin2c`.

### Unsupported GPU architecture / PTX compilation failure
The embedded OptiX PTX shader (`raytrace.cu`) is compiled for `-arch=sm_${CUDA_ARCHITECTURE}`. Rebuild with the matching architecture:

```bash
CUDA_ARCHITECTURE=89 ./build.sh clean
```

### `set_absorption(): incompatible function arguments`
Another `drjit` or `mitsuba` installation (such as a PyPI wheel or a custom `PYTHONPATH`) is shadowing `.deps/mitsuba3/build/python`. Clear conflicting `PYTHONPATH` entries, verify `drjit.__file__`, and rerun `./setup.sh`.

### CUDA initialization failure inside Docker / containers
Verify `nvidia-smi` succeeds inside the container and that the container was started with GPU runtime support (e.g., `docker run --gpus all ...`).

### Out of GPU memory during `render_ad()`
Unlike `render()` and `render_bands()`, `render_ad()` keeps the full Dr.Jit autodiff tape alive in GPU memory until `dr.backward()` completes. Reduce `num_rays`, `max_bounces`, or the number of simultaneous listeners, or split listeners across gradient-accumulation batches.
