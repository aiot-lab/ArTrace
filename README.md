<p align="center">
  <img src="docs/assets/banner.svg" alt="ArTrace Banner" width="100%"/>
</p>

<p align="center">
  <a href="https://developer.nvidia.com/cuda-toolkit"><img src="https://img.shields.io/badge/CUDA-11.8%2B%20%7C%2012.x-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA"></a>
  <a href="https://developer.nvidia.com/rtx/ray-tracing/optix"><img src="https://img.shields.io/badge/NVIDIA%20OptiX-8.0%2B-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="OptiX"></a>
  <a href="https://drjit.readthedocs.io/"><img src="https://img.shields.io/badge/Dr.Jit-Autodiff%20JIT-FF6F00?style=flat-square" alt="Dr.Jit"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"></a>
  <a href="https://isocpp.org/"><img src="https://img.shields.io/badge/C%2B%2B-17%20%2B%20nanobind-00599C?style=flat-square&logo=cplusplus&logoColor=white" alt="C++17"></a>
  <img src="https://img.shields.io/badge/Platform-Linux%20x86__64-FCC624?style=flat-square&logo=linux&logoColor=black" alt="Linux">
  <a href="https://arxiv.org/abs/2612.14390"><img src="https://img.shields.io/badge/arXiv-2612.14390-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="CITATION.cff"><img src="https://img.shields.io/badge/Citation-CITATION.cff-8B5CF6?style=flat-square" alt="Citation"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22C55E?style=flat-square" alt="License: MIT"></a>
</p>

<p align="center">
  <a href="#-visual-showcase">🎨 Visual Showcase</a> •
  <a href="#-key-features">✨ Features</a> •
  <a href="#-quick-start">⚡ Quick Start</a> •
  <a href="#-usage-examples">🚀 Examples</a> •
  <a href="#-documentation">📚 Docs</a> •
  <a href="docs/DEVELOPMENT.md">🛠️ Developer Guide</a> •
  <a href="#-citation">📖 Citation</a>
</p>

---

**ArTrace** is a standalone, GPU-accelerated **differentiable acoustic ray tracer** built with **C++17, CUDA, NVIDIA OptiX, Dr.Jit, and nanobind**. It synthesizes energy-domain room impulse responses (RIRs) for arbitrary 3D triangle meshes and retains the full reverse-mode automatic differentiation graph through Dr.Jit for gradient-based inverse material estimation.

---

## 🎨 Visual Showcase

All figures below are rendered directly by **ArTrace** (`art_engine`) on an NVIDIA GPU.

### 🔊 3D GPU Acoustic Ray Tracing & Energy-Domain RIR
*3D multi-bounce ray trajectories recorded directly from OptiX (`enable_path_recording=True`) alongside dual-listener energy RIRs.*
<p align="center">
  <img src="docs/assets/ray_paths_3d.png" alt="3D Acoustic Ray Paths and Rendered RIR" width="98%"/>
</p>

### 🌈 Single-Pass Multi-Band Synthesis (`Renderer.render_bands`)
*Six octave bands (125 Hz – 4 kHz) evaluated in a single GPU ray-tracing pass with zero per-bounce host syncs, yielding physically consistent frequency-dependent Schroeder EDCs and reverberation times ($T_{20}$).*
<p align="center">
  <img src="docs/assets/multiband_edc.png" alt="Multi-Band Energy Decay Curves and Reverberation Times" width="98%"/>
</p>

### ∂ End-to-End Differentiable Material Optimization (`Renderer.render_ad`)
*Jointly recovering per-material absorption ($\alpha$) and scattering ($s$) across 3 material groups from a target RIR in 60 Adam iterations via fixed-proposal importance sampling.*
<p align="center">
  <img src="docs/assets/differentiable_optimization.png" alt="Differentiable Material Optimization Results" width="98%"/>
</p>

---

## ✨ Key Features

| | Capability | Description |
|---|---|---|
| ⚡ | **Hardware-Accelerated Ray Tracing** | NVIDIA OptiX + Dr.Jit CUDA wavefront kernels for high-bounce acoustic path tracing with next-event estimation (shadow rays) to arbitrary listener arrays. |
| ∂ | **Differentiable Absorption & Scattering** | Exact reverse-mode gradients with respect to per-material absorption ($\alpha$) and scattering ($s$) using unbiased fixed-proposal importance sampling. |
| 🌈 | **Single-Pass Multi-Band Rendering** | `Renderer.render_bands()` traces geometry once and evaluates $B$ octave bands simultaneously without per-bounce CPU-GPU synchronizations, with face-forward normals. |
| 🧭 | **Path Recording & Inspection** | Optional ray segment recording (`segments`, `energies`, `bounce_indices`, `path_segment_counts`) for 3D acoustic visualization and geometry debugging. |
| 📦 | **Self-Contained C++ Engine** | Vendored header-only `spdlog` & `indicators`, embedded OptiX PTX shaders via `bin2c`, and a reproducible one-command `./setup.sh`. |
| 🔥 | **PyTorch-Friendly** | Ready-to-use `torch.autograd.Function` VJP bridge documented in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) for neural acoustic pipelines. |

> [!NOTE]
> Geometry and visibility are currently treated as fixed during differentiation. ArTrace differentiates with respect to acoustic material properties (absorption and scattering), not vertex, source, or listener positions.

---

## ⚡ Quick Start

### 📋 Prerequisites

- 🖥️ **Linux (x86_64)** with an NVIDIA GPU (`nvidia-smi` working)
- 🧰 **Python 3.10**, **CUDA Toolkit** (`nvcc` & `bin2c`), **CMake ≥ 3.20**, **Ninja**, **Git**, **C++17 compiler**
- 🔦 **[NVIDIA OptiX SDK](https://developer.nvidia.com/designworks/optix/download)** (8.0+ recommended), extracted locally

### 🛠️ One-Command Installation

```bash
git clone https://github.com/aiot-lab/ArTrace.git
cd ArTrace
OPTIX_ROOT=/path/to/NVIDIA-OptiX-SDK-8.0.0-linux64-x86_64 ./setup.sh
```

`setup.sh` sets up `.venv` via `uv`, builds a matched source tree of **Mitsuba 3.7.1 + Dr.Jit** (required for nanobind `NB_DOMAIN drjit` ABI compatibility), compiles `art_engine` for your GPU compute capability, and runs the regression tests.

👉 See **[docs/INSTALLATION.md](docs/INSTALLATION.md)** for manual builds, GPU architecture tables, and troubleshooting.

### ▶️ Run the Included Demos

```bash
source .venv/bin/activate

# 🔍 Verify engine backend
python -c "import mitsuba as mi; mi.set_variant('cuda_ad_rgb'); import art_engine; print(art_engine.get_backend_name())"

# 🌈 Forward + 4-band octave EDC rendering demo
python examples/basic_render.py

# ∂ Differentiable material optimization (absorption + scattering)
python examples/optimize_materials.py
```

---

## 🚀 Usage Examples

### 1️⃣ Forward & Multi-Band Rendering

```python
import numpy as np
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
import art_engine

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

### 2️⃣ Differentiable Inverse Rendering

```python
import drjit as dr

alpha = dr.cuda.ad.Float([0.15, 0.30])
scat = dr.cuda.ad.Float([0.10, 0.50])
dr.enable_grad(alpha)
dr.enable_grad(scat)

scene.set_absorption(alpha)
scene.set_scattering(scat)

# Live flat Dr.Jit array of width (num_listeners * ir_size)
rir_ad = renderer.render_ad(sources, listeners)["impulse_response"]
loss = dr.sum(dr.square(rir_ad - target_ad))
dr.backward(loss)

grad_alpha = np.array(dr.grad(alpha))
grad_scat = np.array(dr.grad(scat))
```

---

## 📚 Documentation

| Guide | Topics Covered |
|---|---|
| 📦 **[Installation Guide](docs/INSTALLATION.md)** | System prerequisites, OptiX/CUDA setup, `./setup.sh` & `./build.sh`, GPU SM table, ABI notes, troubleshooting |
| 🎛️ **[Usage Guide](docs/USAGE.md)** | Mesh loading, forward & multi-band rendering, differentiable scattering, path recording, real-room calibration tips |
| 📘 **[API Reference](docs/API.md)** | Complete specification of `art_engine` (`OptixScene`, `Renderer`, config keys, dict schemas) & Python scene helpers |
| 🛠️ **[Developer & Extension Guide](docs/DEVELOPMENT.md)** | Engine architecture, OptiX/Dr.Jit internals, step-by-step recipes for modifying shaders/physics/bindings, PyTorch autograd bridge |

---

## 📂 Repository Structure

```text
ArTrace/
├── README.md                    # Project overview, showcase & quick start
├── LICENSE                      # MIT License
├── CITATION.cff                 # GitHub citation metadata
├── docs/
│   ├── INSTALLATION.md          # 📦 Detailed installation & build guide
│   ├── USAGE.md                 # 🎛️ Rendering & inverse-optimization guide
│   ├── API.md                   # 📘 Complete API & configuration reference
│   ├── DEVELOPMENT.md           # 🛠️ Secondary development & architecture guide
│   └── assets/                  # 🎨 Banner & real GPU-rendered showcase figures
├── setup.sh                     # ⚡ One-command environment + source build script
├── build.sh                     # 🔨 Incremental CMake/Ninja build for art_engine
├── pyproject.toml / uv.lock     # 🐍 Python project metadata & locked dependencies
├── engine/
│   ├── CMakeLists.txt           # CMake build definition for art_engine
│   ├── include/                 # art/ core headers + vendored spdlog/ & indicators/
│   └── src/                     # OptiX/Dr.Jit C++ engine, nanobind bindings & CUDA shaders
├── examples/
│   ├── basic_render.py          # Forward + multi-band EDC rendering demo
│   ├── optimize_materials.py    # End-to-end differentiable material fitting
│   └── box / double_reflector / floor_wall / zind/
├── tests/                       # 🧪 Unit, gradient, multi-band & diagnostic tests
└── scene.py, acoustic_material.py, material_db.py, ...
```

---

## 🧪 Testing & Diagnostics

```bash
source .venv/bin/activate

# Run full regression suite (67 tests)
python -m pytest -q tests

# Focused differentiable gradient & multi-band tests
python -m pytest -q tests/test_differentiable.py tests/test_multiband.py

# Gradient bias & GPU memory scaling diagnostics
python tests/gradient_bias_check.py --num-rays 16384
python tests/scaling_check.py
```

---

## 📖 Citation

If you use **ArTrace** in your research or projects, please cite our paper ([arXiv:2612.14390](https://arxiv.org/abs/2612.14390), also available via GitHub's *Cite this repository* button through [CITATION.cff](CITATION.cff)):

```bibtex
@misc{lyu2026loomleveraginginsitusmart,
  title         = {Loom: Leveraging In-situ Smart Speakers for Scalable Neural Floorplan Inference},
  author        = {Sheng Lyu and Yuemin Yu and Chenshu Wu},
  year          = {2026},
  eprint        = {2612.14390},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SD},
  url           = {https://arxiv.org/abs/2612.14390}
}
```

---

## 📄 License

**ArTrace** is released under the **[MIT License](LICENSE)**.

Third-party components retain their respective licenses:
- Vendored headers in `engine/include/` (`spdlog`, `indicators`): MIT License.
- Build/runtime dependencies fetched separately (`Mitsuba 3` / `Dr.Jit`: BSD 3-Clause License; `NVIDIA OptiX SDK`: NVIDIA OptiX EULA).
