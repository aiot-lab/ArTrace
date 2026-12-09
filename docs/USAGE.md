# 🎛️ Usage Guide

This guide explains how to load 3D room scenes, render single-band and multi-band room impulse responses (RIRs), run differentiable material optimization, record ray paths, and calibrate real-world rooms with **ArTrace**.

> 💡 Looking to customize shaders, add new physics, or wrap ArTrace in PyTorch? See the **[Developer & Secondary Development Guide](DEVELOPMENT.md)**.

---

## 1. Initialization Order

Always initialize Mitsuba's CUDA variant **before** importing `drjit` or `art_engine` so that Dr.Jit and OptiX share the same CUDA context:

```python
import numpy as np
import mitsuba as mi

mi.set_variant("cuda_ad_rgb")

import drjit as dr
dr.detail.set_leak_warnings(False)  # Optional: silence benign Dr.Jit exit warnings

import art_engine
```

---

## 2. Preparing Scene Geometry & Materials

ARTrace operates directly on flat triangle meshes provided as contiguous NumPy arrays:

- `vertices`: `float32` array of shape `(V, 3)` in meters.
- `faces`: `uint32` array of shape `(F, 3)` containing 0-based vertex indices.
- `face_material_ids`: `uint32` array of shape `(F,)` mapping each triangle to a material index `0 .. M-1`.
- `materials`: dictionary with `absorption` and `scattering`, each a 1D `float32` array of length `M` with values in `[0, 1]`.

### Loading from a Mitsuba XML Scene

```python
mi_scene = mi.load_file("examples/box/box.xml")
mesh = mi_scene.shapes()[0]
params = mi.traverse(mesh)

vertices = np.array(params["vertex_positions"], dtype=np.float32).reshape(-1, 3)
faces = np.array(params["faces"], dtype=np.uint32).reshape(-1, 3)
face_material_ids = np.zeros(len(faces), dtype=np.uint32)
```

### Loading from OBJ / PLY / GLTF with `trimesh`

```python
import trimesh

mesh = trimesh.load("room.ply", force="mesh")
geometry = {
    "vertices": np.ascontiguousarray(mesh.vertices, dtype=np.float32),
    "faces": np.ascontiguousarray(mesh.faces, dtype=np.uint32),
    "face_material_ids": np.zeros(len(mesh.faces), dtype=np.uint32),
}
```

### Surface Normal Orientation Note

- `render()` and `render_ad()` use the triangle's **geometric winding normal** `normalize((v1 - v0) x (v2 - v0))`. Ensure interior room walls have inward-facing normals; back-facing triangles can cause rays to transmit into solid geometry.
- `render_bands()` automatically flips normals to face the incoming ray (**face-forward normals**), making it resilient to inconsistent winding in real-world scans.

---

## 3. Forward Rendering (`Renderer.render`)

Create an `OptixScene` and `Renderer`, then pass source and listener dictionaries:

```python
materials = {
    "absorption": np.array([0.15, 0.30, 0.50], dtype=np.float32),
    "scattering": np.array([0.10, 0.35, 0.60], dtype=np.float32),
}
scene = art_engine.OptixScene(geometry, materials)

config = {
    "num_rays": 1 << 16,           # 65,536 rays
    "max_bounces": 30,
    "sound_speed": 343.0,          # m/s
    "ir_duration": 0.5,            # seconds
    "ir_samplerate": 16000,        # Hz -> 8,000 samples
    "use_russian_roulette": True,
    "hemisphere_sampling": False,  # False = omnidirectional sphere, True = cosine hemisphere around source direction
}
renderer = art_engine.Renderer(scene, config)

sources = {
    "position": np.array([0.0, 0.0, 1.2], dtype=np.float32),
    "direction": np.array([1.0, 0.0, 0.0], dtype=np.float32),
    "powers": np.array([1.0], dtype=np.float32),
}
listeners = {
    "position": np.array([[1.0, 1.0, 1.2], [-1.0, 0.5, 1.2]], dtype=np.float32),
    "normal": np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
    "radii": np.array([0.1, 0.1], dtype=np.float32),
}

result = renderer.render(sources, listeners)
rir = result["impulse_response"]   # NumPy float32 array of shape (num_listeners, ir_size)
```

### Understanding the Output

ARTrace renders **energy-domain** room impulse responses (i.e., squared pressure / acoustic intensity per time bin). Key conventions:

- Energy is normalized by `1 / num_rays` for reflected paths.
- Direct sound is computed deterministically per listener via a visibility shadow ray with geometric spreading $1 / (4 \pi d^2)$.
- To compare against a measured pressure RIR $h(t)$, convert the pressure RIR to energy $h(t)^2$ or compute matched energy decay curves (Schroeder EDC).
- Air absorption is not applied inside the kernel; if needed, multiply each frequency band's RIR by $\exp(-2 \alpha_{\text{air}}(f) c t)$ in post-processing.

---

## 4. Fast Multi-Band Rendering (`Renderer.render_bands`)

Acoustic absorption and scattering depend strongly on frequency (e.g., octave bands 250 Hz, 500 Hz, 1 kHz, 2 kHz, 4 kHz). Calling `render()` once per band traces geometry $B$ times.

`Renderer.render_bands()` evaluates **all $B$ frequency bands in a single OptiX trace**:

- Ray paths are sampled using the fixed scattering proposal $q$ (`scattering_proposal`), so ray trajectories are independent of material coefficients.
- Each band carries its own energy along the shared rays and accumulates into its own RIR buffer.
- Avoids per-bounce host synchronizations, retires rays once travel time exceeds `ir_duration`, and uses face-forward normals.

```python
config = {
    "num_rays": 1 << 16,
    "max_bounces": 40,
    "sound_speed": 343.0,
    "ir_duration": 0.4,
    "ir_samplerate": 16000,
    "use_russian_roulette": False,
    "differentiable_scattering": True,
    "scattering_proposal": 0.3,
}
renderer = art_engine.Renderer(scene, config)

num_bands = 4
# Band-major layout: shape [num_bands, num_materials] flattened to 1D C-contiguous float32
absorption_bands = np.array([
    [0.10, 0.20, 0.35],  # Band 0 (e.g., 500 Hz)
    [0.14, 0.25, 0.42],  # Band 1 (e.g., 1 kHz)
    [0.20, 0.32, 0.50],  # Band 2 (e.g., 2 kHz)
    [0.28, 0.40, 0.60],  # Band 3 (e.g., 4 kHz)
], dtype=np.float32)

scattering_bands = np.full((num_bands, 3), 0.30, dtype=np.float32)

out = renderer.render_bands(
    sources,
    listeners,
    np.ascontiguousarray(absorption_bands.ravel()),
    np.ascontiguousarray(scattering_bands.ravel()),
    num_bands,
)
rir_bands = out["impulse_response"]  # shape: (num_bands, num_listeners, ir_size)
```

See `examples/basic_render.py` for a complete runnable script that plots Schroeder Energy Decay Curves across octave bands.

<p align="center">
  <img src="assets/multiband_edc.png" alt="Multi-Band Energy Decay Curves" width="95%"/>
</p>

---

## 5. Differentiable Rendering (`Renderer.render_ad`)

To compute gradients with respect to material properties:

1. Create gradient-enabled Dr.Jit arrays (`dr.cuda.ad.Float`) and call `dr.enable_grad(...)`.
2. Attach them to the scene via `scene.set_absorption(...)` and/or `scene.set_scattering(...)`.
3. Call `renderer.render_ad(sources, listeners)`.
4. Keep the returned `"impulse_response"` as a flat Dr.Jit array while computing your scalar loss.
5. Call `dr.backward(loss)` and read `dr.grad(...)`.

### Differentiable Scattering via Fixed-Proposal Importance Sampling

In standard ray tracing, choosing diffuse vs. specular reflection via a Bernoulli draw with probability $s$ is discrete and has zero pathwise derivative.

When `"differentiable_scattering": True` is set in `config`:

- ARTrace samples diffuse vs. specular continuation from a **fixed proposal probability** $q$ (`scattering_proposal`, strictly in $(0, 1)$).
- Future ray energy is multiplied by the unbiased importance weight:
  - Diffuse branch: $w = s / q$
  - Specular branch: $w = (1 - s) / (1 - q)$
- Both Russian roulette and the material-dependent energy cutoff are automatically disabled so path existence never changes discretely with material parameters.

> **Choosing `scattering_proposal`**: Pick $q$ near the expected range of scattering values (e.g., `0.3` for indoor rooms or `0.5` for general optimization). Setting $q$ very far from the true $s$ increases Monte Carlo weight variance at high bounce counts.

### Bounded Parameterization & Optimization Loop

Always constrain physical coefficients to $(0, 1)$ using a sigmoid/logit transform:

```python
def bounded(theta, low=0.01, high=0.95):
    return low + (high - low) / (1.0 + dr.exp(-theta))

theta_a = dr.cuda.ad.Float(init_logit_a)
theta_s = dr.cuda.ad.Float(init_logit_s)
dr.enable_grad(theta_a)
dr.enable_grad(theta_s)

scene.set_absorption(bounded(theta_a))
scene.set_scattering(bounded(theta_s))

out = renderer.render_ad(sources, listeners)
rir_ad = out["impulse_response"]  # flat dr.cuda.ad.Float of width (L * T)

loss = dr.sum(dr.square(dr.log(rir_ad + 1e-7) - dr.log(target_ad + 1e-7)))
dr.backward(loss)

grad_a = np.array(dr.grad(theta_a), dtype=np.float32)
grad_s = np.array(dr.grad(theta_s), dtype=np.float32)
```

Run the full end-to-end example:

```bash
python examples/optimize_materials.py
# Or a quick smoke test:
python examples/optimize_materials.py --iterations 20 --num-rays 4096 --output renderer_outputs/quick_fit.png
```

<p align="center">
  <img src="assets/differentiable_optimization.png" alt="Differentiable Material Optimization" width="95%"/>
</p>

---

## 6. Path Recording & Visualization

To inspect individual acoustic ray trajectories (useful for debugging geometry leaks, occlusion, or reflections), enable path recording in `config`:

```python
config = {
    "num_rays": 4096,
    "max_bounces": 10,
    "sound_speed": 343.0,
    "ir_duration": 0.3,
    "ir_samplerate": 16000,
    "enable_path_recording": True,
    "max_paths_recording": 100,
}
result = renderer.render(sources, listeners)
path_info = result["path_info"]

segments = path_info["segments"]                    # [N_seg, 6]: (x0, y0, z0, x1, y1, z1)
energies = path_info["energies"]                    # [N_seg]
bounce_indices = path_info["bounce_indices"]        # [N_seg]
counts = path_info["path_segment_counts"]           # [N_paths]
```

> Disable `enable_path_recording` during large-scale rendering or optimization to avoid extra device-to-host copies.

<p align="center">
  <img src="assets/ray_paths_3d.png" alt="3D Acoustic Ray Paths and RIR" width="95%"/>
</p>

---

## 7. Practical Tips for Real-Room Calibration

When calibrating materials against real measured room impulse responses:

1. **Verify geometry & device placement first**: Ensure surveyed wall dimensions, ceiling closure (no open holes leaking rays), and source/microphone coordinates are accurate. Devices placed inside or flush against furniture surfaces will immediately occlude rays.
2. **Match signal representations**: Square pressure RIRs or compare octave-band energy envelopes / Schroeder EDCs rather than raw pressure waveforms.
3. **Align time and gain**: Account for direct-path delay, speaker/microphone frequency response, and measurement noise floor (e.g., Lundeby truncation).
4. **Use semantic material groups**: Group triangles into a small number of physical classes (e.g., wall, floor, ceiling, glass, hard furniture, soft furniture) rather than per-triangle parameters.
5. **Stage the optimization**:
   - First align global gain/delay;
   - Fit a single global absorption coefficient per band;
   - Split absorption across semantic material classes;
   - Unlock scattering after reverberation decay matches approximately;
   - Validate on held-out source/listener placements.

---

## 8. Diagnostics & Performance Tuning

- **Gradient bias check** (`tests/gradient_bias_check.py`): Compares analytic Dr.Jit gradients against central finite differences when energy cutoff / Russian roulette are active vs. disabled.
- **Memory & runtime scaling** (`tests/scaling_check.py`): Benchmarks wall-clock time and peak GPU memory for `render_ad()` across ray counts.
- **Reducing GPU memory in `render_ad()`**: Lower `num_rays`, `max_bounces`, or listener batch size; avoid keeping references to old `render_ad()` outputs across iterations.
