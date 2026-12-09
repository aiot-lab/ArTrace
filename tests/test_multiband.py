"""Regression tests for single-pass multi-band rendering (Renderer.render_bands)."""

from pathlib import Path
import numpy as np
import pytest

import mitsuba as mi

mi.set_variant("cuda_ad_rgb")

import drjit as dr

dr.detail.set_leak_warnings(False)

import art_engine


ROOT = Path(__file__).resolve().parents[1]
NUM_MATERIALS = 3

SOURCES = {
    "position": np.array([0.0, 0.0, 0.0], dtype=np.float32),
    "direction": np.array([1.0, 0.0, 0.0], dtype=np.float32),
    "powers": np.array([1.0], dtype=np.float32),
}
LISTENERS = {
    "position": np.array([[1.0, 1.0, 1.0], [-1.5, 0.5, 0.0]], dtype=np.float32),
    "normal": np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
    "radii": np.array([0.1, 0.1], dtype=np.float32),
}

CONFIG = {
    "num_rays": 1 << 13,
    "max_bounces": 10,
    "sound_speed": 343.0,
    "ir_duration": 0.2,
    "ir_samplerate": 16000,
    "use_russian_roulette": False,
    "hemisphere_sampling": False,
    "differentiable_scattering": True,
    "scattering_proposal": 0.5,
}


@pytest.fixture(scope="module")
def geometry():
    scene = mi.load_file(str(ROOT / "examples" / "box" / "box.xml"))
    params = mi.traverse(scene.shapes()[0])
    vertices = np.array(params["vertex_positions"], dtype=np.float32).reshape(-1, 3)
    faces = np.array(params["faces"], dtype=np.uint32).reshape(-1, 3)
    material_ids = (np.arange(len(faces)) % NUM_MATERIALS).astype(np.uint32)
    return {
        "vertices": vertices,
        "faces": faces,
        "face_material_ids": material_ids,
    }


def test_render_bands_shape_and_monotonic_energy(geometry):
    """Higher absorption bands must yield lower total reflected energy."""
    base_mat = {
        "absorption": np.full(NUM_MATERIALS, 0.2, dtype=np.float32),
        "scattering": np.full(NUM_MATERIALS, 0.3, dtype=np.float32),
    }
    scene = art_engine.OptixScene(geometry, base_mat)
    renderer = art_engine.Renderer(scene, CONFIG)

    absorption = np.array(
        [
            [0.10, 0.15, 0.20],
            [0.30, 0.35, 0.40],
            [0.55, 0.60, 0.65],
        ],
        dtype=np.float32,
    )
    scattering = np.full((3, NUM_MATERIALS), 0.35, dtype=np.float32)

    out = renderer.render_bands(
        SOURCES,
        LISTENERS,
        np.ascontiguousarray(absorption.ravel()),
        np.ascontiguousarray(scattering.ravel()),
        3,
    )
    ir = out["impulse_response"]
    expected_samples = int(CONFIG["ir_duration"] * CONFIG["ir_samplerate"])
    assert ir.shape == (3, len(LISTENERS["position"]), expected_samples)
    assert np.all(np.isfinite(ir))
    assert np.all(ir >= 0.0)

    band_energies = ir.sum(axis=(1, 2))
    assert band_energies[0] > band_energies[1] > band_energies[2] > 0.0


def _inward_box_geometry(half_extent: float = 4.0):
    """Build a closed cube centered at the origin with all triangle normals inward."""
    s = half_extent
    vertices = np.array(
        [
            [-s, -s, -s],
            [ s, -s, -s],
            [ s,  s, -s],
            [-s,  s, -s],
            [-s, -s,  s],
            [ s, -s,  s],
            [ s,  s,  s],
            [-s,  s,  s],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 1, 2], [0, 2, 3],  # z = -s (normal +z)
            [4, 6, 5], [4, 7, 6],  # z = +s (normal -z)
            [0, 5, 1], [0, 4, 5],  # y = -s (normal +y)
            [3, 2, 6], [3, 6, 7],  # y = +s (normal -y)
            [0, 3, 7], [0, 7, 4],  # x = -s (normal +x)
            [1, 5, 6], [1, 6, 2],  # x = +s (normal -x)
        ],
        dtype=np.uint32,
    )
    return {
        "vertices": vertices,
        "faces": faces,
        "face_material_ids": (np.arange(len(faces)) % NUM_MATERIALS).astype(np.uint32),
    }


def test_render_bands_matches_single_band_render():
    """For an inward-facing closed box, render_bands agrees with per-band render()."""
    geometry = _inward_box_geometry()
    absorption = np.array(
        [
            [0.12, 0.22, 0.32],
            [0.35, 0.45, 0.55],
        ],
        dtype=np.float32,
    )
    scattering = np.array(
        [
            [0.20, 0.35, 0.50],
            [0.30, 0.45, 0.60],
        ],
        dtype=np.float32,
    )

    scene = art_engine.OptixScene(
        geometry,
        {"absorption": absorption[0], "scattering": scattering[0]},
    )
    renderer = art_engine.Renderer(scene, CONFIG)

    multi_ir = renderer.render_bands(
        SOURCES,
        LISTENERS,
        np.ascontiguousarray(absorption.ravel()),
        np.ascontiguousarray(scattering.ravel()),
        2,
    )["impulse_response"]

    for b in range(2):
        s_ref = art_engine.OptixScene(
            geometry,
            {"absorption": absorption[b], "scattering": scattering[b]},
        )
        r_ref = art_engine.Renderer(s_ref, CONFIG)
        ref_ir = r_ref.render(SOURCES, LISTENERS)["impulse_response"]
        np.testing.assert_allclose(
            multi_ir[b].sum(axis=-1),
            ref_ir.sum(axis=-1),
            rtol=1e-2,
        )


def test_render_bands_rejects_invalid_inputs(geometry):
    base_mat = {
        "absorption": np.full(NUM_MATERIALS, 0.2, dtype=np.float32),
        "scattering": np.full(NUM_MATERIALS, 0.3, dtype=np.float32),
    }
    scene = art_engine.OptixScene(geometry, base_mat)
    renderer = art_engine.Renderer(scene, CONFIG)

    with pytest.raises(RuntimeError, match="num_bands"):
        renderer.render_bands(
            SOURCES,
            LISTENERS,
            np.zeros(5, dtype=np.float32),
            np.zeros(5, dtype=np.float32),
            2,
        )
