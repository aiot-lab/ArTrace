import pytest
import os
import numpy as np

# Initialize Mitsuba first 
import mitsuba as mi
MITSUBA_VARIANT = "cuda_ad_rgb"
mi.set_variant(MITSUBA_VARIANT)
print(f"Mitsuba variant set to: {MITSUBA_VARIANT}")

# Then initialize DrJIT with CUDA backend
import drjit as dr
dr.set_backend(dr.JitBackend.LLVM)
dr.detail.set_leak_warnings(False)

# Finally import art_engine
import art_engine


@pytest.fixture(scope="session", autouse=True)
def scene():
    """define scene fixture for all tests"""
    scene_path = os.path.join(os.path.dirname(__file__), "../examples/box/box.xml")
    scene = mi.load_file(scene_path)
    mesh = scene.shapes()[0]
    params = mi.traverse(mesh)
    vertices_drjit = params['vertex_positions']
    faces_drjit = params['faces']
    vertices_numpy = np.array(vertices_drjit, dtype=np.float32).reshape(-1, 3)
    faces_numpy = np.array(faces_drjit, dtype=np.uint32).reshape(-1, 3)
    n_faces = len(faces_numpy)
    face_material_ids_numpy = np.zeros(n_faces, dtype=np.uint32)
    materials_numpy = {
        'absorption': np.array([0.1, 0.2, 0.3], dtype=np.float32),
        'scattering': np.array([0.05, 0.1, 0.15], dtype=np.float32)
    }
    geometry = {
        'vertices': vertices_numpy,
        'faces': faces_numpy,
        'face_material_ids': face_material_ids_numpy
    }
    return geometry, materials_numpy

def test_renderer_construct(scene):
    geometry, materials = scene
    config = {
        'num_rays': 1024,
        'max_bounces': 5,
        'sound_speed': 343.0,
        'ir_duration': 0.4,
        'ir_samplerate': 48000,
        'use_russian_roulette': True,
        'geometry': {
            'vertices': geometry['vertices'],
            'faces': geometry['faces'],
            'face_material_ids': geometry['face_material_ids']
        },
        'materials': {
            'absorption': materials['absorption'],
            'scattering': materials['scattering']
        }
    }
    
    renderer = art_engine.Renderer(config)
    assert isinstance(renderer, art_engine.Renderer)
    del renderer, config, scene

def test_renderer_construct_with_jit_scene(scene):
    geometry, materials = scene
    jit_scene = art_engine.OptixScene(geometry, materials)
    config = {
        'num_rays': 1024,
        'max_bounces': 5,
        'sound_speed': 343.0,
        'ir_duration': 0.4,
        'ir_samplerate': 48000,
        'use_russian_roulette': True,
    }
    renderer = art_engine.Renderer(jit_scene, config)
    assert isinstance(renderer, art_engine.Renderer)
    del renderer, jit_scene, config, scene
    
def test_renderer_run(scene):
    geometry, materials = scene
    config = {
        'num_rays': 1024,
        'max_bounces': 5,
        'sound_speed': 343.0,
        'ir_duration': 0.4,
        'ir_samplerate': 48000,
        'use_russian_roulette': True,
        'geometry': {
            'vertices': geometry['vertices'],
            'faces': geometry['faces'],
            'face_material_ids': geometry['face_material_ids']
        },
        'materials': {
            'absorption': materials['absorption'],
            'scattering': materials['scattering']
        }
    }
    renderer = art_engine.Renderer(config)
    
    sources = {
        'position': np.array([0.0, 0.0, 0.0], dtype=np.float32),  # 1D array, shape (3,)
        'direction': np.array([1.0, 0.0, 0.0], dtype=np.float32),  # 1D array, shape (3,)
        'powers': np.array([1.0], dtype=np.float32)
    }
    listeners = {
        'position': np.array([[1.0, 1.0, 1.0]], dtype=np.float32),  # 2D array, shape (1, 3)
        'normal': np.array([[0.0, 1.0, 0.0]], dtype=np.float32),
        'radii': np.array([0.1], dtype=np.float32)
    }
    
    result = renderer.render(sources, listeners)
    del renderer, config, sources, listeners, result, scene
    
def test_renderer_plot(scene):
    geometry, materials = scene
    config = {
        'num_rays': 1024,
        'max_bounces': 10,
        'sound_speed': 343.0,
        'ir_duration': 0.4,
        'ir_samplerate': 48000,
        'use_russian_roulette': True,
        'geometry': {
            'vertices': geometry['vertices'],
            'faces': geometry['faces'],
            'face_material_ids': geometry['face_material_ids']
        },
        'materials': {
            'absorption': materials['absorption'],
            'scattering': materials['scattering']
        }
    }
    renderer = art_engine.Renderer(config)
    
    sources = {
        'position': np.array([0.0, 0.0, 0.0], dtype=np.float32),  # 1D array, shape (3,)
        'direction': np.array([1.0, 0.0, 0.0], dtype=np.float32),  # 1D array, shape (3,)
        'powers': np.array([1.0], dtype=np.float32)
    }
    listeners = {
        'position': np.array([[1.0, 1.0, 1.0]], dtype=np.float32),  # 2D array, shape (1, 3)
        'normal': np.array([[0.0, 1.0, 0.0]], dtype=np.float32),
        'radii': np.array([0.1], dtype=np.float32)
    }
    
    result = renderer.render(sources, listeners)
    assert "impulse_response" in result
    print(f"shape of impulse_response: {result['impulse_response'].shape}")
    from matplotlib import pyplot as plt
    import matplotlib as mpl
    mpl.use('Agg')  # Use a non-interactive backend
    fig, ax = plt.subplots()
    plt.plot(result["impulse_response"].T)
    save_dir = "renderer_outputs"
    import os
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, "impulse_responses.png"))
    del renderer, config, sources, listeners, result, scene
    
    
def test_renderer_path(scene):
    geometry, materials = scene
    config = {
        'num_rays': 1024,
        'max_bounces': 10,
        'sound_speed': 343.0,
        'ir_duration': 0.4,
        'ir_samplerate': 48000,
        'use_russian_roulette': True,
        'geometry': {
            'vertices': geometry['vertices'],
            'faces': geometry['faces'],
            'face_material_ids': geometry['face_material_ids']
        },
        'materials': {
            'absorption': materials['absorption'],
            'scattering': materials['scattering']
        },
        "enable_path_recording": True,
        "max_paths_recording": 100
        
    }
    renderer = art_engine.Renderer(config)
    
    sources = {
    'position': np.array([0.0, 1.0, 0.0], dtype=np.float32),  # 1D array, shape (3,)
    'direction': np.array([1.0, 0.0, 0.0], dtype=np.float32),  # 1D array, shape (3,)
    'powers': np.array([1.0], dtype=np.float32)
    }
    listeners = {
        'position': np.array([[1.0, 1.0, 1.0]], dtype=np.float32),  # 2D array, shape (1, 3)
        'normal': np.array([[0.0, 1.0, 0.0]], dtype=np.float32),
        'radii': np.array([0.1], dtype=np.float32)
    }
    
    result = renderer.render(sources, listeners)
    assert "path_info" in result
    
    path_info = result["path_info"]
    assert "segments" in path_info
    assert "energies" in path_info
    assert "bounce_indices" in path_info
    assert "path_segment_counts" in path_info

    segments = path_info["segments"]
    energies = path_info["energies"]
    bounce_indices = path_info["bounce_indices"]
    path_segment_counts = path_info["path_segment_counts"]
    assert segments.shape[0] == energies.shape[0] == bounce_indices.shape[0]
    assert segments.shape[1] == 6
    
    
    
    
    
   
    del renderer, config, sources, listeners, result, scene, path_info, segments, energies, bounce_indices, path_segment_counts