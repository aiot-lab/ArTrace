"""Measure what a gradient costs at the settings the real rooms are rendered with.

Keeping the response attached to its autodiff graph means retaining every scatter into
it, once per bounce per listener. Whether that fits alongside a 300k-ray trace is the
question that decides if gradient-based fitting is usable here at all, so it is measured
rather than assumed. Run directly; this is a diagnostic, not a test.
"""
import argparse
import time

import numpy as np

import mitsuba as mi

mi.set_variant("cuda_ad_rgb")

import drjit as dr

dr.detail.set_leak_warnings(False)

import art_engine


def build_geometry(num_materials):
    scene = mi.load_file("examples/box/box.xml")
    params = mi.traverse(scene.shapes()[0])
    faces = np.array(params["faces"], dtype=np.uint32).reshape(-1, 3)
    return {
        "vertices": np.array(params["vertex_positions"], dtype=np.float32).reshape(-1, 3),
        "faces": faces,
        "face_material_ids": (np.arange(len(faces)) % num_materials).astype(np.uint32),
    }


def gpu_mem_mb():
    """Memory this process holds on the GPU.

    Dr.Jit does not report its own footprint, and the device-wide free/total figures are
    useless here because the card is shared: other tenants move by gigabytes between
    two reads, which swamps the quantity being measured.
    """
    import os
    import subprocess

    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True).stdout
    except (subprocess.SubprocessError, FileNotFoundError):
        return float("nan")

    pid = os.getpid()
    for line in out.splitlines():
        fields = line.split(",")
        if len(fields) == 2 and fields[0].strip() == str(pid):
            return float(fields[1])
    return 0.0


def run(num_rays, max_bounces, num_listeners, num_materials, differentiable):
    geometry = build_geometry(num_materials)
    absorption = np.full(num_materials, 0.15, dtype=np.float32)
    scattering = np.full(num_materials, 0.30, dtype=np.float32)

    scene = art_engine.OptixScene(
        geometry, {"absorption": absorption, "scattering": scattering})

    config = {
        "num_rays": num_rays,
        "max_bounces": max_bounces,
        "sound_speed": 343.0,
        "ir_duration": 0.7,
        "ir_samplerate": 48000,
        # Matches how the real rooms are rendered, and also avoids the roulette branch.
        "use_russian_roulette": False,
        "enable_path_recording": False,
        "hemisphere_sampling": False,
    }
    renderer = art_engine.Renderer(scene, config)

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

    # Dr.Jit hands freed blocks to a cache rather than back to the driver, so the
    # footprint only becomes readable once that cache is emptied. Measuring after a
    # flush reports what is still referenced, which for the gradient run is the
    # retained graph.
    dr.sync_thread()
    dr.flush_malloc_cache()
    before = gpu_mem_mb()
    start = time.time()

    if differentiable:
        alpha = dr.cuda.ad.Float(absorption)
        dr.enable_grad(alpha)
        scene.set_absorption(alpha)

        ir = renderer.render_ad(sources, listeners)["impulse_response"]
        dr.sync_thread()
        forward_s = time.time() - start
        dr.flush_malloc_cache()
        retained = gpu_mem_mb() - before

        loss = dr.sum(dr.square(ir))
        backward_start = time.time()
        dr.backward(loss)
        grad = np.array(dr.grad(alpha)).ravel()
        dr.sync_thread()
        backward_s = time.time() - backward_start
    else:
        renderer.render(sources, listeners)
        dr.sync_thread()
        forward_s = time.time() - start
        dr.flush_malloc_cache()
        retained = gpu_mem_mb() - before
        backward_s = 0.0
        grad = None

    return {
        "forward_s": forward_s,
        "backward_s": backward_s,
        "retained_mb": retained,
        "grad": grad,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-rays", type=int, default=300000)
    parser.add_argument("--num-listeners", type=int, default=6)
    parser.add_argument("--num-materials", type=int, default=4)
    parser.add_argument("--bounces", type=int, nargs="*",
                        default=[5, 10, 20, 30, 50])
    args = parser.parse_args()

    print(f"rays={args.num_rays}  listeners={args.num_listeners}  "
          f"materials={args.num_materials}")
    print()
    print("bounces |   mode   | forward s | backward s | retained MB | note")
    print("--------+----------+-----------+------------+-------------+------")

    for bounces in args.bounces:
        for differentiable in (False, True):
            label = "grad" if differentiable else "forward"
            try:
                r = run(args.num_rays, bounces, args.num_listeners,
                        args.num_materials, differentiable)
            except Exception as exc:  # noqa: BLE001 - diagnostic wants the reason
                print(f"{bounces:7d} | {label:>8} |     -     |      -     |"
                      f"      -      | {type(exc).__name__}: {str(exc)[:60]}")
                continue
            note = ""
            if r["grad"] is not None:
                note = "grad=" + np.array2string(
                    r["grad"], precision=2, max_line_width=200)
            print(f"{bounces:7d} | {label:>8} | {r['forward_s']:9.2f} |"
                  f" {r['backward_s']:10.2f} | {r['retained_mb']:11.0f} | {note}")


if __name__ == "__main__":
    main()
