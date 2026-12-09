#!/usr/bin/env python3
"""Fit absorption and scattering from a synthetic room impulse response.

The target is rendered once with known material coefficients. The optimization starts
from different coefficients and differentiates the RIR loss through ART. Scattering
uses ART's fixed-proposal estimator, so path choices do not change when its coefficient
changes and Dr.Jit can differentiate the corresponding importance weights.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import mitsuba as mi

mi.set_variant("cuda_ad_rgb")

import drjit as dr  # noqa: E402

dr.detail.set_leak_warnings(False)

import art_engine  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
NUM_MATERIALS = 3
TRUE_ABSORPTION = np.array([0.12, 0.32, 0.58], dtype=np.float32)
TRUE_SCATTERING = np.array([0.10, 0.45, 0.75], dtype=np.float32)
INITIAL_ABSORPTION = np.full(NUM_MATERIALS, 0.40, dtype=np.float32)
INITIAL_SCATTERING = np.full(NUM_MATERIALS, 0.30, dtype=np.float32)

SOURCES = {
    "position": np.array([0.0, 0.0, 0.0], dtype=np.float32),
    "direction": np.array([1.0, 0.0, 0.0], dtype=np.float32),
    "powers": np.array([1.0], dtype=np.float32),
}
LISTENERS = {
    "position": np.array(
        [[1.0, 1.0, 1.0], [-1.5, 0.5, 0.0], [0.5, -1.25, 0.6]],
        dtype=np.float32,
    ),
    "normal": np.tile([0.0, 1.0, 0.0], (3, 1)).astype(np.float32),
    "radii": np.full(3, 0.10, dtype=np.float32),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--num-rays", type=int, default=1 << 14)
    parser.add_argument("--max-bounces", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "renderer_outputs" / "material_optimization.png",
    )
    return parser.parse_args()


def load_geometry() -> dict[str, np.ndarray]:
    scene = mi.load_file(str(ROOT / "examples" / "box" / "box.xml"))
    params = mi.traverse(scene.shapes()[0])
    vertices = np.array(params["vertex_positions"], dtype=np.float32).reshape(-1, 3)
    faces = np.array(params["faces"], dtype=np.uint32).reshape(-1, 3)
    return {
        "vertices": vertices,
        "faces": faces,
        # This demo intentionally spreads triangles over three material groups.
        "face_material_ids": (
            np.arange(len(faces), dtype=np.uint32) % NUM_MATERIALS
        ),
    }


def renderer_config(args: argparse.Namespace) -> dict[str, object]:
    return {
        "num_rays": args.num_rays,
        "max_bounces": args.max_bounces,
        "sound_speed": 343.0,
        "ir_duration": 0.20,
        "ir_samplerate": 16000,
        "use_russian_roulette": False,
        "hemisphere_sampling": False,
        "differentiable_scattering": True,
        "scattering_proposal": 0.5,
    }


def make_renderer(
    geometry: dict[str, np.ndarray],
    absorption: np.ndarray,
    scattering: np.ndarray,
    config: dict[str, object],
) -> tuple[object, object]:
    scene = art_engine.OptixScene(
        geometry,
        {"absorption": absorption, "scattering": scattering},
    )
    return scene, art_engine.Renderer(scene, config)


def logit(values: np.ndarray, low: float = 0.01, high: float = 0.95) -> np.ndarray:
    unit = np.clip((values - low) / (high - low), 1e-5, 1.0 - 1e-5)
    return np.log(unit / (1.0 - unit)).astype(np.float32)


def bounded(theta: object, low: float = 0.01, high: float = 0.95) -> object:
    return low + (high - low) / (1.0 + dr.exp(-theta))


class Adam:
    def __init__(self, values: np.ndarray, learning_rate: float):
        self.values = values
        self.learning_rate = learning_rate
        self.m = np.zeros_like(values)
        self.v = np.zeros_like(values)
        self.step = 0

    def update(self, gradient: np.ndarray) -> None:
        self.step += 1
        self.m = 0.9 * self.m + 0.1 * gradient
        self.v = 0.999 * self.v + 0.001 * gradient * gradient
        m_hat = self.m / (1.0 - 0.9**self.step)
        v_hat = self.v / (1.0 - 0.999**self.step)
        self.values -= self.learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)


def format_values(values: np.ndarray) -> str:
    return np.array2string(values, precision=3, floatmode="fixed")


def main() -> None:
    args = parse_args()
    geometry = load_geometry()
    config = renderer_config(args)

    _, target_renderer = make_renderer(
        geometry, TRUE_ABSORPTION, TRUE_SCATTERING, config
    )
    target = target_renderer.render(SOURCES, LISTENERS)["impulse_response"]
    target_flat = target.astype(np.float32).ravel()
    target_peak = max(float(target_flat.max()), np.finfo(np.float32).tiny)
    target_ad = dr.cuda.ad.Float(target_flat / target_peak)
    active = target_flat / target_peak > 1e-7
    active_count = max(int(active.sum()), 1)
    active_ad = dr.cuda.Bool(active)

    scene, renderer = make_renderer(
        geometry, INITIAL_ABSORPTION, INITIAL_SCATTERING, config
    )
    absorption_optim = Adam(logit(INITIAL_ABSORPTION), args.learning_rate)
    scattering_optim = Adam(logit(INITIAL_SCATTERING), args.learning_rate)

    print("true absorption: ", format_values(TRUE_ABSORPTION))
    print("true scattering: ", format_values(TRUE_SCATTERING))
    print(f"optimizing {NUM_MATERIALS} material groups over {args.iterations} steps")

    for iteration in range(1, args.iterations + 1):
        theta_absorption = dr.cuda.ad.Float(absorption_optim.values)
        theta_scattering = dr.cuda.ad.Float(scattering_optim.values)
        dr.enable_grad(theta_absorption)
        dr.enable_grad(theta_scattering)

        absorption = bounded(theta_absorption)
        scattering = bounded(theta_scattering)
        scene.set_absorption(absorption)
        scene.set_scattering(scattering)

        simulated = renderer.render_ad(SOURCES, LISTENERS)["impulse_response"]
        simulated = simulated / target_peak
        log_error = dr.log(simulated + 1e-7) - dr.log(target_ad + 1e-7)
        loss = dr.sum(dr.select(active_ad, dr.square(log_error), 0.0)) / active_count
        dr.backward(loss)

        absorption_optim.update(
            np.array(dr.grad(theta_absorption), dtype=np.float32).ravel()
        )
        scattering_optim.update(
            np.array(dr.grad(theta_scattering), dtype=np.float32).ravel()
        )

        if iteration == 1 or iteration % 10 == 0 or iteration == args.iterations:
            loss_value = float(np.array(loss).ravel()[0])
            print(
                f"{iteration:03d}  loss={loss_value:.6f}  "
                f"alpha={format_values(np.array(absorption).ravel())}  "
                f"scatter={format_values(np.array(scattering).ravel())}"
            )

    fitted_absorption = np.array(
        bounded(dr.cuda.Float(absorption_optim.values))
    ).ravel()
    fitted_scattering = np.array(
        bounded(dr.cuda.Float(scattering_optim.values))
    ).ravel()
    scene.set_absorption(dr.cuda.ad.Float(fitted_absorption))
    scene.set_scattering(dr.cuda.ad.Float(fitted_scattering))
    fitted = renderer.render(SOURCES, LISTENERS)["impulse_response"]

    print("\nfit complete")
    print("fitted absorption:", format_values(fitted_absorption))
    print("fitted scattering:", format_values(fitted_scattering))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    time_ms = np.arange(target.shape[1]) / config["ir_samplerate"] * 1000.0
    target_db = 10.0 * np.log10(np.maximum(target.sum(axis=0) / target_peak, 1e-9))
    fitted_db = 10.0 * np.log10(np.maximum(fitted.sum(axis=0) / target_peak, 1e-9))
    plt.figure(figsize=(10, 4))
    plt.plot(time_ms, target_db, label="target", linewidth=1.2)
    plt.plot(time_ms, fitted_db, label="fitted", linewidth=1.0, alpha=0.8)
    plt.ylim(-80, 5)
    plt.xlabel("Time (ms)")
    plt.ylabel("Summed RIR energy (dB)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output, dpi=160)
    print(f"saved comparison to {args.output}")


if __name__ == "__main__":
    main()
