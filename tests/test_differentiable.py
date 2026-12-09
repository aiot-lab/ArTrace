"""Check that gradients reaching the materials describe the renderer's behaviour.

The engine's arrays were differentiable types all along, but the response was copied
into NumPy before it reached Python, which severed it from the graph that produced it.
These tests exercise the path that keeps it attached, and compare the gradient it yields
against finite differences of the forward render.

The comparison is only meaningful where the simulation is smooth in the parameter. Ray
paths are decided by geometry and by random numbers drawn from a fixed seed, so they do
not move when absorption changes; absorption only rescales the energy carried along
them. The two termination rules would break that, since both cut paths at a threshold on
energy: Russian roulette is therefore left on and the bounce count kept below the depth
at which it starts, which is the one configuration where neither rule fires.
"""
import numpy as np
import pytest

import mitsuba as mi

mi.set_variant("cuda_ad_rgb")

import drjit as dr

dr.detail.set_leak_warnings(False)

import art_engine

NUM_MATERIALS = 3
ABSORPTION = np.array([0.10, 0.25, 0.40], dtype=np.float32)
SCATTERING = np.array([0.05, 0.10, 0.15], dtype=np.float32)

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

# Russian roulette only engages from bounce 50, so staying below it keeps every path
# alive for the full trace and makes the response a smooth function of absorption.
CONFIG = {
    "num_rays": 1 << 14,
    "max_bounces": 8,
    "sound_speed": 343.0,
    "ir_duration": 0.2,
    "ir_samplerate": 16000,
    "use_russian_roulette": True,
    "hemisphere_sampling": False,
}

DIFFERENTIABLE_SCATTERING_CONFIG = {
    **CONFIG,
    "differentiable_scattering": True,
    "scattering_proposal": 0.5,
}


def _geometry():
    """Box geometry whose faces are spread across all materials.

    Leaving every face on material 0 would make the other coefficients unreachable, and
    a zero gradient would then agree with finite differences for the wrong reason.
    """
    scene = mi.load_file("examples/box/box.xml")
    params = mi.traverse(scene.shapes()[0])
    vertices = np.array(params["vertex_positions"], dtype=np.float32).reshape(-1, 3)
    faces = np.array(params["faces"], dtype=np.uint32).reshape(-1, 3)
    material_ids = (np.arange(len(faces)) % NUM_MATERIALS).astype(np.uint32)
    return {
        "vertices": vertices,
        "faces": faces,
        "face_material_ids": material_ids,
    }


@pytest.fixture(scope="module")
def geometry():
    return _geometry()


def _make(geometry, absorption, scattering=SCATTERING, config=CONFIG):
    """A scene and renderer with the given materials already installed."""
    scene = art_engine.OptixScene(
        geometry,
        {"absorption": np.asarray(absorption, dtype=np.float32),
         "scattering": np.asarray(scattering, dtype=np.float32)},
    )
    return scene, art_engine.Renderer(scene, config)


def _forward_sum(geometry, absorption):
    """Total response energy, computed without touching the autodiff machinery."""
    _, renderer = _make(geometry, absorption)
    return float(renderer.render(SOURCES, LISTENERS)["impulse_response"].sum())


def test_render_ad_returns_live_drjit_array(geometry):
    scene, renderer = _make(geometry, ABSORPTION)
    alpha = dr.cuda.ad.Float(ABSORPTION)
    dr.enable_grad(alpha)
    scene.set_absorption(alpha)

    out = renderer.render_ad(SOURCES, LISTENERS)
    ir = out["impulse_response"]

    assert isinstance(ir, dr.cuda.ad.Float)
    assert dr.width(ir) == out["num_listeners"] * out["ir_size"]
    assert out["num_listeners"] == len(LISTENERS["position"])
    assert dr.grad_enabled(ir), "response is detached from the material it came from"


def test_render_ad_matches_render(geometry):
    """The two entry points must describe the same simulation."""
    scene, renderer = _make(geometry, ABSORPTION)
    reference = renderer.render(SOURCES, LISTENERS)["impulse_response"]

    scene_ad, renderer_ad = _make(geometry, ABSORPTION)
    out = renderer_ad.render_ad(SOURCES, LISTENERS)
    ir = np.array(out["impulse_response"]).reshape(
        out["num_listeners"], out["ir_size"])

    np.testing.assert_allclose(ir, reference, rtol=1e-5, atol=1e-12)


def test_absorption_gradient_matches_finite_differences(geometry):
    scene, renderer = _make(geometry, ABSORPTION)
    alpha = dr.cuda.ad.Float(ABSORPTION)
    dr.enable_grad(alpha)
    scene.set_absorption(alpha)

    loss = dr.sum(renderer.render_ad(SOURCES, LISTENERS)["impulse_response"])
    dr.backward(loss)
    analytic = np.array(dr.grad(alpha)).ravel()

    assert analytic.shape == (NUM_MATERIALS,)
    assert np.any(analytic != 0.0), "no gradient reached the materials"

    eps = 1e-3
    numeric = np.zeros(NUM_MATERIALS)
    for i in range(NUM_MATERIALS):
        plus, minus = ABSORPTION.copy(), ABSORPTION.copy()
        plus[i] += eps
        minus[i] -= eps
        numeric[i] = (_forward_sum(geometry, plus)
                      - _forward_sum(geometry, minus)) / (2 * eps)

    # Absorption removes energy, so more of it must lower the total.
    assert np.all(analytic < 0.0)
    np.testing.assert_allclose(analytic, numeric, rtol=2e-2)


def test_set_absorption_rejects_wrong_width(geometry):
    scene, _ = _make(geometry, ABSORPTION)
    with pytest.raises(RuntimeError, match="material count"):
        scene.set_absorption(dr.cuda.ad.Float([0.1, 0.2]))


def _forward_scattering_loss(geometry, scattering):
    """The same fixed-proposal estimator used by the analytic gradient."""
    _, renderer = _make(
        geometry, ABSORPTION, scattering, DIFFERENTIABLE_SCATTERING_CONFIG)
    ir = renderer.render(SOURCES, LISTENERS)["impulse_response"]
    return float(np.square(ir.astype(np.float64)).sum())


def test_scattering_gradient_matches_finite_differences(geometry):
    """Fixed-proposal importance weights expose the scattering derivative."""
    scene, renderer = _make(
        geometry, ABSORPTION, SCATTERING, DIFFERENTIABLE_SCATTERING_CONFIG)
    scattering = dr.cuda.ad.Float(SCATTERING)
    dr.enable_grad(scattering)
    scene.set_scattering(scattering)

    ir = renderer.render_ad(SOURCES, LISTENERS)["impulse_response"]
    loss = dr.sum(dr.square(ir))
    dr.backward(loss)
    analytic = np.array(dr.grad(scattering)).ravel()

    eps = 1e-3
    numeric = np.zeros(NUM_MATERIALS)
    for i in range(NUM_MATERIALS):
        plus, minus = SCATTERING.copy(), SCATTERING.copy()
        plus[i] += eps
        minus[i] -= eps
        numeric[i] = (
            _forward_scattering_loss(geometry, plus)
            - _forward_scattering_loss(geometry, minus)
        ) / (2 * eps)

    assert np.any(analytic != 0.0), "no gradient reached scattering"
    np.testing.assert_allclose(analytic, numeric, rtol=2e-2, atol=1e-8)


def test_set_scattering_rejects_wrong_width(geometry):
    scene, _ = _make(geometry, ABSORPTION)
    with pytest.raises(RuntimeError, match="material count"):
        scene.set_scattering(dr.cuda.ad.Float([0.1, 0.2]))
