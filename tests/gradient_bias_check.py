"""Measure how far the gradient drifts once path termination depends on absorption.

Absorption reaches the response two ways. It scales the energy carried along a path,
which is smooth and differentiates exactly. It also decides when a path stops, through a
threshold comparison on that same energy, and a comparison has zero derivative almost
everywhere: autodiff cannot see that a slightly different coefficient would have kept a
ray alive one bounce longer.

Only the first applies when neither termination rule fires, which is the regime the
correctness test pins down. The rooms are rendered with Russian roulette off, so the
energy threshold is live and the gradient is biased by whatever the rays crossing it
were about to contribute. This reports that gap against central differences.

Run directly; this is a diagnostic, not a test.
"""
import argparse
import time

import numpy as np

import mitsuba as mi

mi.set_variant("cuda_ad_rgb")

import drjit as dr

dr.detail.set_leak_warnings(False)

import art_engine

NUM_MATERIALS = 4
SCATTERING = np.full(NUM_MATERIALS, 0.30, dtype=np.float32)

# Ray energy is the product of (1 - absorption) over the bounces so far, and the
# threshold cuts a path once that falls to 1e-4 of where it started. The coefficient
# therefore decides whether the rule fires at all within the traced depth.
TERMINATION_RATIO = 1e-4


def termination_bounce(absorption):
    """Bounce at which a uniformly-absorbing path first falls below the threshold."""
    return np.log(TERMINATION_RATIO) / np.log(1.0 - absorption)


def geometry():
    scene = mi.load_file("examples/box/box.xml")
    params = mi.traverse(scene.shapes()[0])
    faces = np.array(params["faces"], dtype=np.uint32).reshape(-1, 3)
    return {
        "vertices": np.array(params["vertex_positions"], dtype=np.float32).reshape(-1, 3),
        "faces": faces,
        "face_material_ids": (np.arange(len(faces)) % NUM_MATERIALS).astype(np.uint32),
    }


def make_scene(geom, absorption, num_rays, bounces, roulette):
    scene = art_engine.OptixScene(
        geom, {"absorption": np.asarray(absorption, dtype=np.float32),
               "scattering": SCATTERING})
    config = {
        "num_rays": num_rays,
        "max_bounces": bounces,
        "sound_speed": 343.0,
        "ir_duration": 0.7,
        "ir_samplerate": 48000,
        "use_russian_roulette": roulette,
        "enable_path_recording": False,
        "hemisphere_sampling": False,
    }
    return scene, art_engine.Renderer(scene, config)


def sources_listeners(num_listeners):
    rng = np.random.default_rng(0)
    sources = {
        "position": np.array([0.0, 0.0, 0.0], dtype=np.float32),
        "direction": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        "powers": np.array([1.0], dtype=np.float32),
    }
    listeners = {
        "position": rng.uniform(-1.5, 1.5, (num_listeners, 3)).astype(np.float32),
        "normal": np.tile([0.0, 1.0, 0.0], (num_listeners, 1)).astype(np.float32),
        "radii": np.full(num_listeners, 0.05, dtype=np.float32),
    }
    return sources, listeners


def loss_of(geom, absorption, num_rays, bounces, roulette, src, lis):
    """Forward-only objective, matching the one differentiated below."""
    _, renderer = make_scene(geom, absorption, num_rays, bounces, roulette)
    ir = renderer.render(src, lis)["impulse_response"]
    return float(np.square(ir.astype(np.float64)).sum())


def analytic_grad(geom, base, num_rays, bounces, roulette, src, lis):
    scene, renderer = make_scene(geom, base, num_rays, bounces, roulette)
    alpha = dr.cuda.ad.Float(base)
    dr.enable_grad(alpha)
    scene.set_absorption(alpha)
    loss = dr.sum(dr.square(renderer.render_ad(src, lis)["impulse_response"]))
    dr.backward(loss)
    return np.array(dr.grad(alpha)).ravel().astype(np.float64)


def numeric_grad(geom, base, num_rays, bounces, roulette, src, lis, eps):
    out = np.zeros(NUM_MATERIALS)
    for i in range(NUM_MATERIALS):
        plus, minus = base.copy(), base.copy()
        plus[i] += eps
        minus[i] -= eps
        out[i] = (loss_of(geom, plus, num_rays, bounces, roulette, src, lis)
                  - loss_of(geom, minus, num_rays, bounces, roulette, src, lis)) / (2 * eps)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-rays", type=int, default=100000)
    parser.add_argument("--num-listeners", type=int, default=6)
    parser.add_argument("--eps", type=float, default=3e-3,
                        help="Central-difference step. Too small and float32 "
                             "cancellation in the forward loss dominates the result.")
    parser.add_argument("--bounces", type=int, default=50)
    parser.add_argument("--absorption", type=float, nargs="*",
                        default=[0.15, 0.30, 0.45, 0.60])
    args = parser.parse_args()

    geom = geometry()
    src, lis = sources_listeners(args.num_listeners)

    print(f"rays={args.num_rays}  listeners={args.num_listeners}  "
          f"materials={NUM_MATERIALS}  bounces={args.bounces}  "
          f"eps={args.eps:.0e}  loss=sum(ir^2)")
    print("Roulette is off, as in the production renders, so the energy threshold is "
          "the rule in play.")
    print()
    header = ("  alpha | cutoff at | threshold |     mode    | max rel.err |"
              " median rel.err")
    print(header)
    print("-" * len(header))

    for alpha in args.absorption:
        base = np.full(NUM_MATERIALS, alpha, dtype=np.float32)
        cutoff = termination_bounce(alpha)
        fires = cutoff < args.bounces

        # The smooth reference keeps roulette on and stays under the depth at which it
        # engages, so neither rule fires and the gradient is exact by construction.
        for label, bounces, roulette in (
                ("reference", min(args.bounces, 8), True),
                ("production", args.bounces, False)):
            analytic = analytic_grad(geom, base, args.num_rays, bounces, roulette,
                                     src, lis)
            numeric = numeric_grad(geom, base, args.num_rays, bounces, roulette,
                                   src, lis, args.eps)
            rel = np.abs(analytic - numeric) / np.maximum(np.abs(numeric), 1e-30)
            print(f"  {alpha:.2f}  |   {cutoff:6.1f}  |"
                  f" {'ACTIVE' if fires else '  --  ':^9} | {label:^11} |"
                  f" {rel.max():11.2e} | {np.median(rel):14.2e}")
        print()


if __name__ == "__main__":
    main()
