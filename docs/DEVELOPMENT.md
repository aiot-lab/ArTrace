# 🛠️ Developer & Secondary Development Guide

This guide is designed for researchers and engineers who want to understand **ArTrace**'s internals, modify the C++/CUDA/OptiX ray-tracing kernels, add new physical models or Python bindings, or integrate ArTrace into larger differentiable pipelines (such as PyTorch neural acoustic networks).

---

## 🧭 Table of Contents

- [1. System Architecture](#-1-system-architecture)
- [2. Codebase Map](#-2-codebase-map)
- [3. How OptiX, Dr.Jit & nanobind Interoperate](#-3-how-optix-drjit--nanobind-interoperate)
- [4. How Autodiff Flows Through the Renderer](#-4-how-autodiff-flows-through-the-renderer)
- [5. Secondary Development Recipes](#-5-secondary-development-recipes)
  - [Recipe A: Adding a New Renderer Configuration Option](#recipe-a-adding-a-new-renderer-configuration-option)
  - [Recipe B: Adding Custom Source Directivity or Receiver Patterns](#recipe-b-adding-custom-source-directivity-or-receiver-patterns)
  - [Recipe C: Extending Material Models & Per-Band Physics](#recipe-c-extending-material-models--per-band-physics)
  - [Recipe D: Modifying OptiX CUDA Shaders (`raytrace.cu`)](#recipe-d-modifying-optix-cuda-shaders-raytracecu)
  - [Recipe E: Exposing New C++ APIs to Python via nanobind](#recipe-e-exposing-new-c-apis-to-python-via-nanobind)
  - [Recipe F: Bridging Dr.Jit Gradients with PyTorch (`torch.autograd.Function`)](#recipe-f-bridging-drjit-gradients-with-pytorch-torchautogradfunction)
- [6. Debugging, Testing & Profiling Workflow](#-6-debugging-testing--profiling-workflow)

---

## 🏗️ 1. System Architecture

ArTrace splits responsibilities cleanly across four layers:

```mermaid
flowchart TB
    subgraph PY["🐍 Python Layer"]
        USER["User Scripts / PyTorch / Optimizers"]
        HELPER["High-Level Helpers (scene.py, acoustic_material.py, material_db.py)"]
    end

    subgraph NB["🔌 nanobind Bridge (NB_DOMAIN drjit)"]
        BIND["engine/src/art_engine.cpp\nOptixScene & Renderer bindings"]
    end

    subgraph CPP["⚙️ C++17 + Dr.Jit Engine"]
        SCENE["OptixJitScene (scene_jit.cpp)\nGAS / IAS / SBT / trace() / trace_fast() / trace_any()"]
        REND["Renderer (renderer.cpp)\nrender() · render_ad() · render_bands()"]
    end

    subgraph GPU["🚀 NVIDIA GPU (CUDA + OptiX)"]
        DRJIT["Dr.Jit CUDA & Autodiff JIT\nFused wave-front kernels & AD tape"]
        OPTIX["OptiX PTX Shaders (raytrace.cu)\n__closesthit__ch · __miss__ms · __anyhit__shadow"]
    end

    USER --> BIND
    HELPER --> USER
    BIND --> SCENE
    BIND --> REND
    REND --> SCENE
    REND --> DRJIT
    SCENE --> OPTIX
    DRJIT <--> OPTIX
```

### Key Design Principles

1. **Wavefront GPU Path Tracing**: Rather than a monolithic mega-kernel, `Renderer` expresses ray generation, shading, next-event estimation (NEE), scattering, and IR accumulation using Dr.Jit vectorized types (`art::Float`, `art::Vector3f`). Dr.Jit JIT-compiles fused CUDA kernels on the fly.
2. **Embedded PTX Shaders**: `engine/CMakeLists.txt` compiles `engine/src/shaders/raytrace.cu` into PTX with `nvcc --ptx` and embeds it directly into the C++ binary via `bin2c` (`extern "C" const char ptx_string[]`), so there are no external `.ptx` files to locate at runtime.
3. **Shared nanobind Type Domain**: `art_engine` is built with `nanobind_add_module(art_engine NB_DOMAIN drjit ...)` against the exact Dr.Jit source tree used by Mitsuba, allowing `dr.cuda.ad.Float` objects to cross Python ↔ C++ without copying or detaching gradients.

---

## 🗺️ 2. Codebase Map

| Path | Role | When to Edit |
|---|---|---|
| `engine/CMakeLists.txt` | CMake build, OptiX/CUDA discovery, PTX→C++ embedding, `art_engine` target | Adding new `.cpp` / `.cu` files, compile flags, or libraries |
| `engine/include/art/core.h` | Core Dr.Jit type aliases (`Float`, `FloatP`, `Vector3f`, `Mask`, etc.) | Changing numeric precision or adding shared vector/matrix types |
| `engine/include/art/ray.h` | `Ray<T>` and `Hit` (`DRJIT_STRUCT`) definitions | Adding extra hit attributes (e.g., barycentrics, shading normals) |
| `engine/src/shaders/device_types.h` | Shared host/device POD structs (`HitGroupData`, `Payload`) | Passing extra per-mesh buffers into OptiX shaders via SBT |
| `engine/src/shaders/raytrace.cu` | OptiX closest-hit, miss, and shadow any-hit/miss CUDA programs | Modifying ray-triangle intersection outputs or custom primitives |
| `engine/src/scene_jit.{h,cpp}` | OptiX GAS/IAS/SBT lifecycle, Dr.Jit OptiX pipeline setup, `trace*()` methods | Dynamic geometry updates, multi-instance scenes, new material buffers |
| `engine/src/renderer.{h,cpp}` | `Renderer` constructors, `render_impl()`, `render()`, `render_ad()`, `render_bands()` | New acoustic transport physics, directivity, BRDFs, air absorption |
| `engine/src/art_engine.cpp` | `NB_MODULE(art_engine, m)` Python bindings | Exposing new methods, classes, or config APIs to Python |
| `engine/src/progress_manager.h` | CLI progress bar wrapper (`indicators` + `spdlog`) | Customizing logging or headless verbosity |
| `tests/test_differentiable.py` | Analytic vs. central finite-difference gradient tests | **Always add/run after changing differentiable math!** |
| `tests/test_multiband.py` | Multi-band consistency and monotonicity tests | **Always run after editing `render_bands()`!** |

---

## 🔌 3. How OptiX, Dr.Jit & nanobind Interoperate

### 3.1 Ray Tracing via `drjit-core/optix.h`

`OptixJitScene` uses Dr.Jit's native OptiX integration (`jit_optix_configure_pipeline`, `jit_optix_configure_sbt`, `jit_optix_ray_trace`):

- **Primary rays** (`trace()` / `trace_fast()`): Launch with `sbt_handle_` and 5 `uint32` payload slots:
  - `payload[0]`: float bits of hit distance `t` (`1e16f` on miss)
  - `payload[1]`: `primitive_id` (`0xFFFFFFFF` on miss)
  - `payload[2..4]`: float bits of geometric normal `(nx, ny, nz)`
- **Shadow rays** (`trace_any()`): Launch with `shadow_sbt_handle_` and 1 payload slot (`occluded` = `0` or `1`), using `OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT`.

> ⚠️ **Important Dr.Jit + OptiX Rule**: Dr.Jit supports **one Shader Binding Table (SBT) per fused kernel**. Therefore, you must call `dr::eval(...)` between a primary `trace_fast()` (using `sbt_handle_`) and a shadow `trace_any()` (using `shadow_sbt_handle_`), as done in `Renderer::render_bands()` (`renderer.cpp:985`). Notice that `dr::eval()` launches a GPU kernel asynchronously without blocking the CPU host thread, whereas `dr::sync_thread()` or scalar host reads (`[0]`) force a CPU-GPU sync.

### 3.2 Two Type Families in `core.h`

- **Differentiable types** (`Float = dr::DiffArray<JitBackend::CUDA, float>`, `Vector3f`, `UInt32`): Used throughout `Renderer` so energy, weights, and `ir` automatically record an autodiff graph whenever inputs have gradients enabled.
- **Primal / non-differentiable types** (`FloatP = dr::CUDAArray<float>`, `UInt32P`): Used for OptiX acceleration structures, SBT buffers, and indices that do not carry gradients.

---

## ∂ 4. How Autodiff Flows Through the Renderer

1. **Attaching leaf variables**: Calling `scene.set_absorption(alpha)` or `scene.set_scattering(scat)` stores a gradient-enabled `dr::DiffArray` inside `OptixJitScene::materials_`.
2. **Forward pass (`render_ad`)**: Every bounce gathers per-face `alpha` and `scat` via `dr::gather`, scales ray energy by `(1 - alpha)` and importance weights `s / q` or `(1 - s) / (1 - q)`, and scatters contributions into `Float ir` via `dr::scatter_add`.
3. **Detaching vs. retaining**:
   - `render()` copies `ir` into a CPU NumPy array (`dr::store`), detaching it from the graph.
   - `render_ad()` returns `output.ir` directly as a flat `dr.cuda.ad.Float` of width `num_listeners * ir_size`.
4. **Why discrete decisions break gradients**:
   - Any branch whose mask depends on a differentiable parameter (e.g., Bernoulli diffuse sampling `u < s`, energy-threshold termination `energy > 1e-4`, or energy-based Russian roulette) has zero derivative across the threshold and introduces **gradient bias**.
   - Setting `"differentiable_scattering": True` replaces `u < s` with fixed-proposal sampling `u < q` plus continuous importance weights, and disables material-dependent path termination.

---

## 🔧 5. Secondary Development Recipes

### Recipe A: Adding a New Renderer Configuration Option

Suppose you want to add an air-attenuation coefficient `air_absorption` (in Np/m) to `config`:

1. **Declare the member** in `engine/src/renderer.h`:
   ```cpp
   float air_absorption_ = 0.0f;
   ```
2. **Parse it in BOTH constructors** in `engine/src/renderer.cpp` (`Renderer(scene, config)` and `Renderer(config)`):
   ```cpp
   if (config.contains("air_absorption")) {
       air_absorption_ = nb::cast<float>(config["air_absorption"]);
   }
   ```
3. **Apply it during transport** (e.g., on direct sound and each bounce segment of length `dist`):
   ```cpp
   energy *= dr::exp(-2.f * air_absorption_ * segment_dist);
   ```
4. **Rebuild & test**:
   ```bash
   source .venv/bin/activate
   ./build.sh
   python -m pytest -q tests/test_differentiable.py tests/test_multiband.py
   ```

---

### Recipe B: Adding Custom Source Directivity or Receiver Patterns

- **Source emission / directivity**: Edit Section 5 (*Initialize Rays*) of `Renderer::render_impl()` (`engine/src/renderer.cpp:222`) and `Renderer::render_bands()` (`engine/src/renderer.cpp:936`).
  - You can modulate initial ray `energy` by an angular gain function $G(\theta, \phi)$ relative to `source_dir` (e.g., cardioid $0.5 + 0.5 \cos\theta$, or a spherical harmonic / lookup table gathered via `dr::gather`), and apply the same directivity factor to the direct-sound path.
- **Directional microphones**: In `render_impl()` and `render_bands()`, `listeners["normal"]` is already passed from Python. Load `listener_normal` just like `listener_pos` and weight each NEE contribution by the microphone polar pattern $M(-\text{pdir} \cdot \mathbf{n}_{\text{listener}})$.

---

### Recipe C: Extending Material Models & Per-Band Physics

To add a new per-material property (for example, transmission coefficient `transmission` for thin partitions/windows):

1. Add `Float transmission;` to `art::AcousticMaterial` in `engine/src/scene_jit.h`.
2. Load it in `OptixJitScene::OptixJitScene()` (optional key with default zeros for backward compatibility) and add getter/setter `transmission()` / `set_transmission(const Float&)`.
3. Expose `.def("transmission", ...)` and `.def("set_transmission", ...)` in `engine/src/art_engine.cpp`.
4. Incorporate it into reflection/transmission branching in `engine/src/renderer.cpp` (use fixed-proposal importance sampling if you want gradients with respect to `transmission`!).
5. Add a finite-difference gradient test in `tests/test_differentiable.py`.

---

### Recipe D: Modifying OptiX CUDA Shaders (`raytrace.cu`)

Suppose you want closest-hit to also return triangle barycentric coordinates `(u, v)`:

1. Increase `pipeline_compile_options_.numPayloadValues` in `engine/src/scene_jit.cpp` (e.g., from `5` to `7`).
2. In `engine/src/shaders/raytrace.cu`, read `float2 bary = optixGetTriangleBarycentrics();` inside `__closesthit__ch()` and write them to `optixSetPayload_5` and `optixSetPayload_6` (and zero them in `__miss__ms()`).
3. Update `OptixJitScene::trace()` and `trace_fast()` in `engine/src/scene_jit.cpp` to pass 7 payload slots to `jit_optix_ray_trace(...)` and store them into `hit.uv`.
4. Run `./build.sh` — CMake automatically detects changes to `raytrace.cu`, recompiles PTX via `nvcc`, regenerates `ptx_embedded.cpp` via `bin2c`, and relinks `art_engine`.

---

### Recipe E: Exposing New C++ APIs to Python via nanobind

In `engine/src/art_engine.cpp`, follow these conventions:

- **Dr.Jit differentiable arrays** (zero-copy, keeps AD graph): accept/return `art::Float`, `art::Vector3f`, `art::UInt32` directly.
- **CPU NumPy arrays** (fast bulk input): use `nb::ndarray<float, nb::ndim<1>, nb::c_contig>` (or `nb::shape<-1, 3>`).
- **Returning new NumPy arrays**: allocate heap buffer, copy via `dr::store(buffer, dr_arr)`, and wrap with an `nb::capsule` deleter so Python owns memory safely without leaks (see `Renderer::render()` in `engine/src/renderer.cpp:846`).

---

### Recipe F: Bridging Dr.Jit Gradients with PyTorch (`torch.autograd.Function`)

You can plug ArTrace directly into any PyTorch loss, neural network, or optimizer (`torch.optim.Adam`) using a lightweight custom `torch.autograd.Function` that forwards PyTorch's upstream gradient (`grad_output`) into Dr.Jit's VJP (`dr.set_grad` + `dr.backward`):

```python
import numpy as np
import torch
import mitsuba as mi

mi.set_variant("cuda_ad_rgb")
import drjit as dr
import art_engine


class ArTraceRenderFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, alpha_t, scat_t, scene, renderer, sources, listeners):
        alpha_dr = dr.cuda.ad.Float(alpha_t.detach().cpu().numpy().astype(np.float32))
        scat_dr = dr.cuda.ad.Float(scat_t.detach().cpu().numpy().astype(np.float32))
        dr.enable_grad(alpha_dr)
        dr.enable_grad(scat_dr)

        scene.set_absorption(alpha_dr)
        scene.set_scattering(scat_dr)

        out = renderer.render_ad(sources, listeners)
        ir_dr = out["impulse_response"]
        shape = (out["num_listeners"], out["ir_size"])

        # Keep Dr.Jit graph alive for backward()
        ctx.dr_refs = (alpha_dr, scat_dr, ir_dr)
        ir_np = np.array(ir_dr, dtype=np.float32).reshape(shape)
        return torch.from_numpy(ir_np).to(alpha_t.device)

    @staticmethod
    def backward(ctx, grad_output):
        alpha_dr, scat_dr, ir_dr = ctx.dr_refs
        grad_flat = grad_output.detach().contiguous().cpu().numpy().astype(np.float32).ravel()
        dr.set_grad(ir_dr, dr.cuda.Float(grad_flat))
        dr.backward_from(ir_dr)

        g_alpha = torch.from_numpy(np.array(dr.grad(alpha_dr), dtype=np.float32)).to(grad_output.device)
        g_scat = torch.from_numpy(np.array(dr.grad(scat_dr), dtype=np.float32)).to(grad_output.device)
        ctx.dr_refs = None
        return g_alpha, g_scat, None, None, None, None
```

Usage with PyTorch:

```python
alpha = torch.tensor([0.2, 0.3, 0.4], requires_grad=True)
scat = torch.tensor([0.3, 0.3, 0.3], requires_grad=True)
rir = ArTraceRenderFn.apply(alpha, scat, scene, renderer, sources, listeners)
loss = torch.nn.functional.mse_loss(torch.log(rir + 1e-7), torch.log(target + 1e-7))
loss.backward()
print(alpha.grad, scat.grad)
```

---

## 🔍 6. Debugging, Testing & Profiling Workflow

### Verbose Engine Logging

By default, `engine/CMakeLists.txt` sets `-DSPDLOG_ACTIVE_LEVEL=SPDLOG_LEVEL_WARNING`. To enable per-bounce diagnostic logging during development, build in Debug mode or change the macro to `SPDLOG_LEVEL_DEBUG`:

```bash
BUILD_TYPE=Debug ./build.sh
```

In Python, you can also enable Dr.Jit kernel validation:

```python
dr.set_flag(dr.JitFlag.Debug, True)
```

### Mandatory Verification Before Committing

1. **Full regression suite**:
   ```bash
   python -m pytest -q tests
   ```
2. **Finite-difference gradient check**: Whenever you modify any physics or weighting in `renderer.cpp`, verify analytic gradients against central finite differences:
   ```bash
   python -m pytest -q tests/test_differentiable.py
   python tests/gradient_bias_check.py --num-rays 16384
   ```
3. **Performance & GPU memory scaling**:
   ```bash
   python tests/scaling_check.py
   ```
4. **Code hygiene**: Never commit `.so` binaries, `engine/build/`, `.venv/`, or `.deps/`. Keep `uv.lock` synchronized (`uv lock --check`) if you add Python dependencies to `pyproject.toml`.
