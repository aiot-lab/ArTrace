# ARTrace (ART): Differentiable GPU Acoustic Ray Tracing

**ARTrace** is a standalone, GPU-accelerated differentiable acoustic ray tracer built with C++17, CUDA, NVIDIA OptiX, Dr.Jit, and nanobind. It synthesizes energy-domain room impulse responses (RIRs) for arbitrary 3D triangle meshes and supports end-to-end reverse-mode automatic differentiation through Dr.Jit for inverse material estimation.

## Key Features

- **Hardware-accelerated ray tracing**: Uses NVIDIA OptiX and Dr.Jit's CUDA JIT backend for fast high-bounce acoustic path tracing with next-event estimation (shadow rays) to arbitrary listener arrays.
- **Differentiable acoustic materials**: Computes exact gradients of rendered RIRs with respect to per-material **absorption** and **scattering** coefficients (via fixed-proposal importance sampling) for gradient-based material calibration.
- **Single-pass multi-band rendering**: `Renderer.render_bands()` traces ray paths once and simultaneously evaluates multiple frequency/octave bands without per-bounce host synchronization.
- **Multiple listeners & path visualization**: Renders an arbitrary number of listener positions in a single pass and optionally records ray path segments, bounce indices, and energies for visualization.
- **Self-contained C++ engine**: Header-only C++ dependencies (`spdlog`, `indicators`) are vendored in `engine/include/`, and `setup.sh` builds a matched source tree of Mitsuba, Dr.Jit, and the `art_engine` Python extension.

> **Current scope**: Geometry and visibility are treated as fixed during differentiation. ARTrace provides gradients with respect to acoustic material properties (absorption and scattering), not vertex, source, or listener coordinates.

---

## Quick Start

### Prerequisites

- **OS & GPU**: Linux with an NVIDIA GPU (CUDA compute capability 7.0+ / RTX or Data Center GPUs) and working `nvidia-smi`
- **Toolchain**: Python 3.10, CUDA Toolkit (`nvcc` and `bin2c`), CMake >= 3.20, Ninja, Git, C++17 compiler
- **OptiX SDK**: [NVIDIA OptiX SDK](https://developer.nvidia.com/designworks/optix/download) (8.0+ recommended), extracted locally

### One-Command Installation

```bash
OPTIX_ROOT=/path/to/NVIDIA-OptiX-SDK-8.0.0-linux64-x86_64 ./setup.sh
```

`setup.sh` creates `.venv`, installs locked Python dependencies via `uv`, fetches and builds Mitsuba 3.7.1 + Dr.Jit from source (required for nanobind ABI compatibility), compiles `art_engine` for your detected GPU architecture, and runs the test suite.

For detailed instructions, custom builds, and troubleshooting, see **[docs/INSTALLATION.md](docs/INSTALLATION.md)**.

### Verify & Run Examples

```bash
source .venv/bin/activate

# 1. Verify import
python -c "import mitsuba as mi; mi.set_variant('cuda_ad_rgb'); import art_engine; print(art_engine.get_backend_name())"

# 2. Forward & multi-band rendering example
python examples/basic_render.py

# 3. Differentiable material optimization (absorption + scattering)
python examples/optimize_materials.py
```

---

## Minimal Usage Examples

### Forward & Multi-Band Rendering

```python
import numpy as np
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
import art_engine

# Define triangle mesh and per-face material indices
geometry = {
    "vertices": vertices.astype(np.float32),             # [V, 3]
    "faces": faces.astype(np.uint32),                    # [F, 3]
    "face_material_ids": material_ids.astype(np.uint32), # [F]
}
materials = {
    "absorption": np.array([0.15, 0.30], dtype=np.float32),
    "scattering": np.array([0.10, 0.50], dtype=np.float32),
}
config = {
    "num_rays": 1 << 14,
    "max_bounces": 20,
    "sound_speed": 343.0,
    "ir_duration": 0.3,
    "ir_samplerate": 16000,
    "use_russian_roulette": False,
    "differentiable_scattering": True,
    "scattering_proposal": 0.3,
}
sources = {
    "position": np.array([0.0, 0.0, 1.2], dtype=np.float32),
    "direction": np.array([1.0, 0.0, 0.0], dtype=np.float32),
    "powers": np.array([1.0], dtype=np.float32),
}
listeners = {
    "position": np.array([[1.0, 1.0, 1.2]], dtype=np.float32),
    "normal": np.array([[0.0, 1.0, 0.0]], dtype=np.float32),
    "radii": np.array([0.05], dtype=np.float32),
}

scene = art_engine.OptixScene(geometry, materials)
renderer = art_engine.Renderer(scene, config)

# Single-band RIR -> NumPy array [num_listeners, ir_size]
rir = renderer.render(sources, listeners)["impulse_response"]

# Multi-band RIR in a single trace -> NumPy array [num_bands, num_listeners, ir_size]
num_bands = 4
alpha_bands = np.tile(materials["absorption"], num_bands).astype(np.float32)
scat_bands = np.tile(materials["scattering"], num_bands).astype(np.float32)
rir_bands = renderer.render_bands(
    sources, listeners, alpha_bands, scat_bands, num_bands
)["impulse_response"]
```

### Differentiable Rendering (Inverse Material Fitting)

```python
import drjit as dr

alpha = dr.cuda.ad.Float([0.15, 0.30])
scat = dr.cuda.ad.Float([0.10, 0.50])
dr.enable_grad(alpha)
dr.enable_grad(scat)

scene.set_absorption(alpha)
scene.set_scattering(scat)

# Returns a flat live Dr.Jit array of length (num_listeners * ir_size)
rir_ad = renderer.render_ad(sources, listeners)["impulse_response"]
loss = dr.sum(dr.square(rir_ad - target_ad))
dr.backward(loss)

grad_alpha = np.array(dr.grad(alpha))
grad_scat = np.array(dr.grad(scat))
```

---

## Documentation

- **[Installation Guide](docs/INSTALLATION.md)** — Prerequisites, OptiX/CUDA setup, automated & manual builds, architecture flags, and troubleshooting.
- **[Usage Guide](docs/USAGE.md)** — Forward rendering, multi-band rendering, differentiable scattering, inverse material optimization, path recording, and real-room calibration tips.
- **[API Reference](docs/API.md)** — Complete specification of `art_engine` classes, dictionary schemas, configuration flags, and high-level Python scene utilities.

---

## Repository Structure

```text
arttrace/
├── README.md                    # Project overview and quick start
├── CITATION.cff                 # GitHub citation metadata
├── docs/
│   ├── INSTALLATION.md          # Detailed installation & build guide
│   ├── USAGE.md                 # Rendering & inverse-optimization guide
│   └── API.md                   # Complete API & configuration reference
├── setup.sh                     # One-command environment + source build script
├── build.sh                     # Incremental CMake/Ninja build for art_engine
├── pyproject.toml               # Python project metadata & dependencies
├── uv.lock                      # Locked dependency versions
├── engine/
│   ├── CMakeLists.txt           # CMake build definition for art_engine
│   ├── include/
│   │   ├── art/                 # Core C++ Dr.Jit/Ray type headers
│   │   ├── spdlog/              # Vendored header-only logging library
│   │   └── indicators/          # Vendored header-only progress bar library
│   └── src/
│       ├── art_engine.cpp       # nanobind Python module bindings
│       ├── renderer.{h,cpp}     # Forward, autodiff, and multi-band renderer
│       ├── scene_jit.{h,cpp}    # OptiX GAS/IAS/SBT & Dr.Jit tracing bridge
│       └── shaders/             # OptiX CUDA PTX shaders (raytrace.cu)
├── examples/
│   ├── basic_render.py          # Forward + multi-band rendering demo
│   ├── optimize_materials.py    # End-to-end differentiable material fitting
│   ├── box/                     # Simple box room mesh & Mitsuba scene
│   ├── double_reflector/        # Double-reflector test geometry
│   ├── floor_wall/              # Floor-wall test geometry
│   └── zind/                    # Multi-room floorplan example meshes
├── tests/                       # Unit, gradient, multi-band & diagnostic tests
├── scene.py                     # High-level Mitsuba scene wrapper
├── acoustic_material.py         # Frequency-dependent acoustic material model
├── acoustic_device.py           # Transmitter/receiver base abstraction
├── transmitter.py / receiver.py # Acoustic source & microphone wrappers
├── material_db.py               # Material library loader
└── mp3d_material_config.json    # Matterport3D acoustic material presets
```

---

## Running Tests

```bash
source .venv/bin/activate

# Full test suite
python -m pytest -q tests

# Focused differentiable gradient & multi-band tests
python -m pytest -q tests/test_differentiable.py tests/test_multiband.py
```

Diagnostic scripts for gradient bias and GPU memory scaling are also included under `tests/`:

```bash
python tests/gradient_bias_check.py --num-rays 16384
python tests/scaling_check.py
```

---

## Citation

If you use **ArTrace** in your research or projects, please cite this repository (also available via GitHub's *Cite this repository* button through [CITATION.cff](CITATION.cff)):

```bibtex
@software{artrace2026,
  author  = {{AIoT Lab}},
  title   = {{ArTrace: Differentiable GPU Acoustic Ray Tracing}},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/aiot-lab/ArTrace}
}
```
