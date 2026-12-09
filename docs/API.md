# 📘 API Reference

This document describes the complete Python API exposed by the compiled `art_engine` extension module as well as the high-level Python scene and material helpers included in **ArTrace**.

> 🛠️ Want to add new methods, shaders, or PyTorch autograd bindings? See the **[Developer & Secondary Development Guide](DEVELOPMENT.md)**.

---

## 1. Core Engine Module (`art_engine`)

### Module Functions

#### `art_engine.get_backend_name() -> str`
Returns `"OptiX + Dr.Jit Backend"`. Useful for verifying that the compiled extension is loaded properly.

---

### `art_engine.OptixScene`

Manages GPU triangle geometry, OptiX acceleration structures (GAS/IAS), shader binding tables (SBT), and Dr.Jit acoustic material buffers.

#### Constructor

```python
scene = art_engine.OptixScene(geometry: dict, materials: dict)
```

**`geometry` dictionary**:

| Key | Type | Shape | Required | Description |
|---|---|---|---|---|
| `"vertices"` | `np.ndarray[float32]` (C-contiguous) | `(V, 3)` | Yes | 3D vertex coordinates in meters |
| `"faces"` | `np.ndarray[uint32]` (C-contiguous) | `(F, 3)` | Yes | 0-based triangle vertex indices |
| `"face_material_ids"` | `np.ndarray[uint32]` (C-contiguous) | `(F,)` | Yes | Material index per face in `[0, M - 1]` |

**`materials` dictionary**:

| Key | Type | Shape | Required | Description |
|---|---|---|---|---|
| `"absorption"` | `np.ndarray[float32]` (CPU, C-contiguous) | `(M,)` | Yes | Per-material energy absorption coefficient $\alpha \in [0, 1]$ |
| `"scattering"` | `np.ndarray[float32]` (CPU, C-contiguous) | `(M,)` | Yes | Per-material scattering coefficient $s \in [0, 1]$ |

#### Methods

| Method | Signature | Description |
|---|---|---|
| `handle()` | `() -> int` | Returns the underlying `OptixTraversableHandle` (IAS). |
| `vertices_for_renderer()` | `() -> dr.cuda.ad.Array3f` | Returns scene vertices in Dr.Jit SoA format. |
| `face_material_ids_for_renderer()` | `() -> dr.cuda.ad.UInt32` | Returns per-face material IDs as a Dr.Jit array. |
| `absorption()` | `() -> dr.cuda.ad.Float` | Returns the current per-material absorption coefficients on GPU. |
| `scattering()` | `() -> dr.cuda.ad.Float` | Returns the current per-material scattering coefficients on GPU. |
| `set_absorption(absorption)` | `(dr.cuda.ad.Float) -> None` | Replaces scene absorption coefficients. Must have the same length `M` as initialized. Pass a gradient-enabled array (`dr.enable_grad`) to differentiate through `render_ad()`. |
| `set_scattering(scattering)` | `(dr.cuda.ad.Float) -> None` | Replaces scene scattering coefficients. Must have the same length `M`. Pass a gradient-enabled array with `differentiable_scattering=True` in `Renderer` config to differentiate through `render_ad()`. |

---

### `art_engine.Renderer`

Executes GPU acoustic path tracing and next-event estimation against an `OptixScene`.

#### Constructors

```python
# Recommended: attach an existing OptixScene (required for set_absorption / set_scattering)
renderer = art_engine.Renderer(scene: art_engine.OptixScene, config: dict)

# Convenience: construct OptixScene internally from config["geometry"] and config["materials"]
renderer = art_engine.Renderer(config: dict)
```

#### `config` Dictionary Specification

| Key | Type | Default | Required | Description |
|---|---|---|---|---|
| `"num_rays"` | `int` | — | Yes | Number of acoustic rays emitted from the source |
| `"max_bounces"` | `int` | — | Yes | Maximum number of surface reflections per ray |
| `"sound_speed"` | `float` | — | Yes | Speed of sound in m/s (typically `343.0`) |
| `"ir_duration"` | `float` | — | Yes | Impulse response length in seconds |
| `"ir_samplerate"` | `int` | — | Yes | Sampling rate in Hz (number of bins is `int(ir_duration * ir_samplerate)`) |
| `"use_russian_roulette"` | `bool` | `True` | No | Enables Russian roulette termination starting at bounce 50 (when `False`, a fixed energy cutoff is used in non-differentiable mode; both are disabled when `differentiable_scattering=True`) |
| `"hemisphere_sampling"` | `bool` | `False` | No | `False`: uniform omnidirectional sphere emission; `True`: cosine-weighted hemisphere around `sources["direction"]` |
| `"differentiable_scattering"` | `bool` | `False` | No | Enables fixed-proposal importance sampling for unbiased differentiable scattering gradients and disables material-dependent path termination |
| `"scattering_proposal"` | `float` | `0.5` | No | Fixed diffuse sampling probability $q \in (0, 1)$ used by `differentiable_scattering` and `render_bands()` |
| `"enable_path_recording"` | `bool` | `False` | No | Records a subset of ray path segments and returns them in `result["path_info"]` |
| `"max_paths_recording"` | `int` | `100` | No | Maximum number of ray paths recorded when `enable_path_recording=True` |
| `"geometry"` | `dict` | — | Only for `Renderer(config)` | Same schema as `OptixScene` `geometry` |
| `"materials"` | `dict` | — | Only for `Renderer(config)` | Same schema as `OptixScene` `materials` |

#### Source & Listener Dictionary Schemas

**`sources` dictionary**:

| Key | Type | Shape | Description |
|---|---|---|---|
| `"position"` | `np.ndarray[float32]` | `(3,)` | 3D source position `(x, y, z)` in meters |
| `"direction"` | `np.ndarray[float32]` | `(3,)` | Source orientation vector (used when `hemisphere_sampling=True`) |
| `"powers"` | `np.ndarray[float32]` | `(1,)` | Source power metadata |

**`listeners` dictionary**:

| Key | Type | Shape | Description |
|---|---|---|---|
| `"position"` | `np.ndarray[float32]` (C-contiguous) | `(L, 3)` | 3D positions of `L` listeners in meters |
| `"normal"` | `np.ndarray[float32]` | `(L, 3)` | Listener orientation normals |
| `"radii"` | `np.ndarray[float32]` | `(L,)` | Listener sphere radii metadata |

#### Rendering Methods

##### `renderer.render(sources, listeners) -> dict`

Runs forward ray tracing and copies the resulting impulse response to CPU as a detached NumPy array.

**Returns**:
- `"impulse_response"`: `np.ndarray[float32]` of shape `(L, T)` where `T = int(ir_duration * ir_samplerate)`.
- `"path_info"` *(present only if `enable_path_recording=True`)*: dictionary containing:
  - `"segments"`: `np.ndarray[float32]` of shape `(N_seg, 6)` — `[x0, y0, z0, x1, y1, z1]`
  - `"energies"`: `np.ndarray[float32]` of shape `(N_seg,)` — ray energy on each segment
  - `"bounce_indices"`: `np.ndarray[uint32]` of shape `(N_seg,)` — bounce depth of each segment
  - `"path_segment_counts"`: `np.ndarray[uint32]` of shape `(N_paths,)` — segment count per recorded ray

##### `renderer.render_ad(sources, listeners) -> dict`

Runs differentiable ray tracing and returns the live Dr.Jit array attached to the autodiff graph.

**Returns**:
- `"impulse_response"`: flat `dr.cuda.ad.Float` of width `L * T` (row-major `[listener_0_samples..., listener_1_samples..., ...]`).
- `"num_listeners"`: `int` (`L`).
- `"ir_size"`: `int` (`T`).
- `"path_info"`: *(present only if `enable_path_recording=True`)*.

##### `renderer.render_bands(sources, listeners, absorption, scattering, num_bands) -> dict`

Evaluates `num_bands` frequency bands in a single ray-tracing pass using fixed-proposal importance sampling (`scattering_proposal`), face-forward normals, and zero per-bounce host syncs.

**Parameters**:
- `sources`: source dictionary (`"position"` required).
- `listeners`: listener dictionary (`"position"` required).
- `absorption`: 1D C-contiguous `np.ndarray[float32]` of length `num_bands * num_materials` in **band-major** order (`absorption[b * M + m]`).
- `scattering`: 1D C-contiguous `np.ndarray[float32]` of length `num_bands * num_materials` in **band-major** order (`scattering[b * M + m]`).
- `num_bands`: `int` ($B \ge 1$).

**Returns**:
- `"impulse_response"`: `np.ndarray[float32]` of shape `(num_bands, L, T)`.

---

## 2. High-Level Python Helpers

ARTrace also includes optional PyTorch-based scene and material helper modules at the repository root:

| Module | Key Classes / Functions | Purpose |
|---|---|---|
| `constants.py` | `PI`, `SPEED_OF_SOUND`, `Z_AIR`, `EPS`, `FREQ_BAND` | Physical constants and standard frequency bands |
| `acoustic_material.py` | `AcousticMaterial` | Frequency-interpolated absorption, diffusion/scattering, and complex acoustic reflection coefficients |
| `material_db.py` | `read_material_db()`, `register_material()` | Loads acoustic material presets from `mp3d_material_config.json` |
| `acoustic_device.py` | `AcousticDevice` | Base class for 3D acoustic devices (position, orientation, `look_at()`) |
| `transmitter.py` | `Transmitter` | Acoustic sound source abstraction |
| `receiver.py` | `Receiver` | Acoustic receiver/microphone abstraction |
| `object.py` | `Object` | Scene mesh object bound to an `AcousticMaterial` |
| `scene.py` | `Scene` | High-level Mitsuba XML scene container managing materials, transmitters, receivers, and frequency properties |
| `utils.py` | `interp1d()` | PyTorch-compatible 1D linear interpolation helper |
