#!/usr/bin/env python3
"""Minimal forward and multi-band RIR rendering example using ARTrace (art_engine).

Demonstrates:
1. Loading triangle mesh geometry from a Mitsuba XML scene;
2. Rendering a single-band room impulse response with ``Renderer.render()``;
3. Rendering multiple octave bands in a single ray-tracing pass with
   ``Renderer.render_bands()``;
4. Saving energy-decay / RIR plots to ``renderer_outputs/basic_render.png``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import mitsuba as mi

mi.set_variant("cuda_ad_rgb")

import drjit as dr  # noqa: E402

dr.detail.set_leak_warnings(False)

import art_engine  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-rays", type=int, default=1 << 14)
    parser.add_argument("--max-bounces", type=int, default=20)
    parser.add_argument("--duration", type=float, default=0.30)
    parser.add_argument("--samplerate", type=int, default=16000)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "renderer_outputs" / "basic_render.png",
    )
    return parser.parse_args()


def load_box_geometry(num_materials: int = 3) -> dict[str, np.ndarray]:
    scene = mi.load_file(str(ROOT / "examples" / "box" / "box.xml"))
    params = mi.traverse(scene.shapes()[0])
    vertices = np.array(params["vertex_positions"], dtype=np.float32).reshape(-1, 3)
    faces = np.array(params["faces"], dtype=np.uint32).reshape(-1, 3)
    return {
        "vertices": vertices,
        "faces": faces,
        "face_material_ids": (np.arange(len(faces), dtype=np.uint32) % num_materials),
    }


def main() -> None:
    args = parse_args()
    num_materials = 3
    geometry = load_box_geometry(num_materials=num_materials)

    # 1. Single-band forward render
    materials = {
        "absorption": np.array([0.15, 0.25, 0.40], dtype=np.float32),
        "scattering": np.array([0.15, 0.30, 0.50], dtype=np.float32),
    }
    config = {
        "num_rays": args.num_rays,
        "max_bounces": args.max_bounces,
        "sound_speed": 343.0,
        "ir_duration": args.duration,
        "ir_samplerate": args.samplerate,
        "use_russian_roulette": False,
        "hemisphere_sampling": False,
        "differentiable_scattering": True,
        "scattering_proposal": 0.3,
    }
    sources = {
        "position": np.array([0.0, 0.0, 0.0], dtype=np.float32),
        "direction": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "powers": np.array([1.0], dtype=np.float32),
    }
    listeners = {
        "position": np.array([[1.0, 1.0, 1.0], [-1.2, 0.6, 0.2]], dtype=np.float32),
        "normal": np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
        "radii": np.array([0.1, 0.1], dtype=np.float32),
    }

    scene = art_engine.OptixScene(geometry, materials)
    renderer = art_engine.Renderer(scene, config)

    single_res = renderer.render(sources, listeners)
    rir = single_res["impulse_response"]  # [num_listeners, ir_size]
    print(f"Single-band RIR shape: {rir.shape}, total energy: {rir.sum():.4e}")

    # 2. Multi-band forward render in one trace (e.g., 4 octave bands: 500, 1k, 2k, 4k Hz)
    band_labels = ["500 Hz", "1 kHz", "2 kHz", "4 kHz"]
    num_bands = len(band_labels)
    # Band-major layout: [num_bands, num_materials] flattened to 1D contiguous float32
    absorption_bands = np.array(
        [
            [0.10, 0.18, 0.30],  # 500 Hz
            [0.14, 0.24, 0.38],  # 1 kHz
            [0.20, 0.32, 0.48],  # 2 kHz
            [0.28, 0.42, 0.58],  # 4 kHz
        ],
        dtype=np.float32,
    )
    scattering_bands = np.array(
        [
            [0.15, 0.20, 0.30],
            [0.20, 0.28, 0.40],
            [0.25, 0.35, 0.48],
            [0.30, 0.42, 0.55],
        ],
        dtype=np.float32,
    )

    multi_res = renderer.render_bands(
        sources,
        listeners,
        np.ascontiguousarray(absorption_bands.ravel()),
        np.ascontiguousarray(scattering_bands.ravel()),
        num_bands,
    )
    rir_bands = multi_res["impulse_response"]  # [num_bands, num_listeners, ir_size]
    print(f"Multi-band RIR shape:  {rir_bands.shape}")
    for b, label in enumerate(band_labels):
        print(f"  {label:>6s} energy (listener 0): {rir_bands[b, 0].sum():.4e}")

    # 3. Plot Schroeder Energy Decay Curves (EDC) for listener 0 across bands
    args.output.parent.mkdir(parents=True, exist_ok=True)
    time_ms = np.arange(rir_bands.shape[-1]) / args.samplerate * 1000.0
    plt.figure(figsize=(9, 4))
    for b, label in enumerate(band_labels):
        e = rir_bands[b, 0].astype(np.float64)
        edc = np.cumsum(e[::-1])[::-1]
        edc_db = 10.0 * np.log10(np.maximum(edc / max(edc[0], 1e-30), 1e-8))
        plt.plot(time_ms, edc_db, label=label, linewidth=1.4)
    plt.ylim(-60, 2)
    plt.xlabel("Time (ms)")
    plt.ylabel("Normalized EDC (dB)")
    plt.title("ARTrace Multi-Band Energy Decay Curves (Box Room, Listener 0)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output, dpi=160)
    print(f"Saved EDC plot to {args.output}")


if __name__ == "__main__":
    main()
