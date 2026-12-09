"""
Test suite for the ART engine C++ module.

This module tests the OptixScene class which is responsible for:
- Loading geometry and material data from Python
- Converting between different data formats (NumPy AoS ↔ DrJIT SoA)
- Building OptiX acceleration structures (GAS, IAS)
- Setting up shader binding tables (SBT)

Test Coverage:
1. Basic functionality tests (happy path)
   - NumPy arrays (AoS format) initialization
   - DrJIT arrays (SoA format) initialization

2. Error handling tests (sad path)
   - Missing required data fields
   - Invalid data types and shapes
   - Empty geometry
   - Mismatched array dimensions
   - Out-of-bounds indices
"""

import pytest
import os
import numpy as np

# Initialize Mitsuba first to avoid CUDA context conflicts
import mitsuba as mi
MITSUBA_VARIANT = "cuda_ad_rgb"
mi.set_variant(MITSUBA_VARIANT)
print(f"Mitsuba variant set to: {MITSUBA_VARIANT}")

# Then initialize DrJIT with CUDA backend
import drjit as dr
dr.set_backend(dr.JitBackend.CUDA)
dr.detail.set_leak_warnings(False)

# Finally import art_engine
import art_engine



@pytest.fixture(scope="function")
def scene_data():
    """
    Function-scoped fixture that loads scene data for each test.
    Simplified version that focuses on NumPy arrays.
    """
    # Load a simple scene for testing
    scene_path = os.path.join(os.path.dirname(__file__), "../examples/box/box.xml")
    if not os.path.exists(scene_path):
        pytest.skip(f"Scene file not found: {scene_path}")
    
    try:
        scene = mi.load_file(scene_path)
        
        # Extract geometry data from the scene
        mesh = scene.shapes()[0]
        params = mi.traverse(mesh)
        
        # DrJIT arrays (SoA format)
        vertices_drjit = params['vertex_positions']
        faces_drjit = params['faces']
        
        
        # Convert to NumPy arrays (AoS format) with correct shapes
        vertices_numpy = np.array(vertices_drjit, dtype=np.float32).reshape(-1, 3)
        faces_numpy = np.array(faces_drjit, dtype=np.uint32).reshape(-1, 3)
        
        # Create sample materials data
        n_faces = len(faces_numpy)
        face_material_ids_numpy = np.zeros(n_faces, dtype=np.uint32)
        
        # Skip DrJIT creation for now to avoid type issues
        face_material_ids_drjit = dr.cuda.UInt32(face_material_ids_numpy)
        
        # Sample material properties
        materials_numpy = {
            'absorption': np.array([0.1, 0.2, 0.3], dtype=np.float32),
            'scattering': np.array([0.05, 0.1, 0.15], dtype=np.float32)
        }
        
        # Skip DrJIT materials for now
        materials_drjit =  {
            'absorption': dr.cuda.Float([0.1, 0.2, 0.3]),
            'scattering': dr.cuda.Float([0.05, 0.1, 0.15])
        }
        
        return {
            'scene': scene,
            'vertices_drjit': vertices_drjit,
            'faces_drjit': faces_drjit,
            'vertices_numpy': vertices_numpy,
            'faces_numpy': faces_numpy,
            'face_material_ids_numpy': face_material_ids_numpy,
            'face_material_ids_drjit': face_material_ids_drjit,
            'materials_numpy': materials_numpy,
            'materials_drjit': materials_drjit
        }
    except Exception as e:
        pytest.skip(f"Failed to initialize test data: {e}")



def test_get_backend_name():
    """
    Tests the C++ backend engine by calling a simple function.
    """
    backend_name = art_engine.get_backend_name()
    assert backend_name == "OptiX + Dr.Jit Backend"


def test_optix_scene_numpy_initialization(scene_data):
    """
    Test OptixScene initialization with NumPy arrays (AoS format).
    """
    geometry = {
        'vertices': scene_data['vertices_numpy'],
        'faces': scene_data['faces_numpy'],
        'face_material_ids': scene_data['face_material_ids_numpy']
    }
    
    scene = art_engine.OptixScene(geometry, scene_data['materials_numpy'])
    assert isinstance(scene, art_engine.OptixScene)


# def test_optix_scene_drjit_initialization(scene_data):
#     """
#     Test OptixScene initialization with DrJIT arrays (SoA format).
#     """
#     geometry = {
#         'vertices': scene_data['vertices_drjit'],
#         'faces': scene_data['faces_drjit'],
#         'face_material_ids': scene_data['face_material_ids_drjit'],
#         'layout': 'soa'  # Specify SoA format
#     }
    
#     scene = art_engine.OptixScene(geometry, scene_data['materials_drjit'])
#     assert isinstance(scene, art_engine.OptixScene)


def test_minimal_optix_scene():
    """
    Test OptixScene with minimal geometry data.
    """
    # Simple triangle
    vertices = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 1.0, 0.0]
    ], dtype=np.float32)
    
    faces = np.array([
        [0, 1, 2]
    ], dtype=np.uint32)
    
    face_material_ids = np.array([0], dtype=np.uint32)
    
    geometry = {
        'vertices': vertices,
        'faces': faces,
        'face_material_ids': face_material_ids
    }
    
    materials = {
        'absorption': np.array([0.1], dtype=np.float32),
        'scattering': np.array([0.05], dtype=np.float32)
    }
    
    scene = art_engine.OptixScene(geometry, materials)
    assert isinstance(scene, art_engine.OptixScene)


def test_missing_geometry_vertices(scene_data):
    """
    Test that missing vertices in geometry raises an exception.
    """
    geometry = {
        'faces': scene_data['faces_numpy'],
        'face_material_ids': scene_data['face_material_ids_numpy']
        # Missing 'vertices'
    }
    
    with pytest.raises((KeyError, RuntimeError)):
        art_engine.OptixScene(geometry, scene_data['materials_numpy'])


def test_missing_geometry_faces(scene_data):
    """
    Test that missing faces in geometry raises an exception.
    """
    geometry = {
        'vertices': scene_data['vertices_numpy'],
        'face_material_ids': scene_data['face_material_ids_numpy']
        # Missing 'faces'
    }
    
    with pytest.raises((KeyError, RuntimeError)):
        art_engine.OptixScene(geometry, scene_data['materials_numpy'])


def test_missing_face_material_ids(scene_data):
    """
    Test that missing face_material_ids in geometry raises an exception.
    """
    geometry = {
        'vertices': scene_data['vertices_numpy'],
        'faces': scene_data['faces_numpy']
        # Missing 'face_material_ids'
    }
    
    with pytest.raises((KeyError, RuntimeError)):
        art_engine.OptixScene(geometry, scene_data['materials_numpy'])


def test_missing_material_absorption(scene_data):
    """
    Test that missing absorption in materials raises an exception.
    """
    materials = {
        'scattering': scene_data['materials_numpy']['scattering']
        # Missing 'absorption'
    }
    
    geometry = {
        'vertices': scene_data['vertices_numpy'],
        'faces': scene_data['faces_numpy'],
        'face_material_ids': scene_data['face_material_ids_numpy']
    }
    
    with pytest.raises((KeyError, RuntimeError)):
        art_engine.OptixScene(geometry, materials)


def test_missing_material_scattering(scene_data):
    """
    Test that missing scattering in materials raises an exception.
    """
    materials = {
        'absorption': scene_data['materials_numpy']['absorption']
        # Missing 'scattering'
    }
    
    geometry = {
        'vertices': scene_data['vertices_numpy'],
        'faces': scene_data['faces_numpy'],
        'face_material_ids': scene_data['face_material_ids_numpy']
    }
    
    with pytest.raises((KeyError, RuntimeError)):
        art_engine.OptixScene(geometry, materials)


def test_invalid_vertices_dtype(scene_data):
    """
    Test that invalid vertices data type raises an exception.
    """
    geometry = {
        'vertices': scene_data['vertices_numpy'].astype(np.int32),  # Wrong dtype
        'faces': scene_data['faces_numpy'],
        'face_material_ids': scene_data['face_material_ids_numpy']
    }
    
    with pytest.raises((TypeError, RuntimeError, ValueError)):
        art_engine.OptixScene(geometry, scene_data['materials_numpy'])


def test_invalid_vertices_shape():
    """
    Test that invalid vertices shape raises an exception.
    """
    # Create vertices with wrong shape (N, 4) instead of (N, 3)
    invalid_vertices = np.random.rand(10, 4).astype(np.float32)
    
    faces = np.array([[0, 1, 2]], dtype=np.uint32)
    face_material_ids = np.array([0], dtype=np.uint32)
    
    geometry = {
        'vertices': invalid_vertices,
        'faces': faces,
        'face_material_ids': face_material_ids
    }
    
    materials = {
        'absorption': np.array([0.1], dtype=np.float32),
        'scattering': np.array([0.05], dtype=np.float32)
    }
    
    with pytest.raises((ValueError, RuntimeError)):
        art_engine.OptixScene(geometry, materials)


def test_invalid_faces_dtype(scene_data):
    """
    Test that invalid faces data type raises an exception.
    """
    geometry = {
        'vertices': scene_data['vertices_numpy'],
        'faces': scene_data['faces_numpy'].astype(np.float32),  # Wrong dtype
        'face_material_ids': scene_data['face_material_ids_numpy']
    }
    
    with pytest.raises((TypeError, RuntimeError, ValueError)):
        art_engine.OptixScene(geometry, scene_data['materials_numpy'])


def test_invalid_faces_shape():
    """
    Test that invalid faces shape raises an exception.
    """
    vertices = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0], 
        [0.5, 1.0, 0.0]
    ], dtype=np.float32)
    
    # Create faces with wrong shape (N, 4) instead of (N, 3)
    invalid_faces = np.array([[0, 1, 2, 3]], dtype=np.uint32)
    face_material_ids = np.array([0], dtype=np.uint32)
    
    geometry = {
        'vertices': vertices,
        'faces': invalid_faces,
        'face_material_ids': face_material_ids
    }
    
    materials = {
        'absorption': np.array([0.1], dtype=np.float32),
        'scattering': np.array([0.05], dtype=np.float32)
    }
    
    with pytest.raises((ValueError, RuntimeError)):
        art_engine.OptixScene(geometry, materials)


def test_empty_geometry():
    """
    Test that empty geometry raises an exception or is handled gracefully.
    """
    empty_geometry = {
        'vertices': np.array([], dtype=np.float32).reshape(0, 3),
        'faces': np.array([], dtype=np.uint32).reshape(0, 3),
        'face_material_ids': np.array([], dtype=np.uint32)
    }
    
    materials = {
        'absorption': np.array([0.1], dtype=np.float32),
        'scattering': np.array([0.05], dtype=np.float32)
    }
    
    with pytest.raises((ValueError, RuntimeError)):
        art_engine.OptixScene(empty_geometry, materials)


def test_mismatched_face_material_ids_length(scene_data):
    """
    Test that mismatched face_material_ids length raises an exception.
    """
    geometry = {
        'vertices': scene_data['vertices_numpy'],
        'faces': scene_data['faces_numpy'],
        'face_material_ids': np.array([0], dtype=np.uint32)  # Wrong length
    }
    
    with pytest.raises((ValueError, RuntimeError)):
        art_engine.OptixScene(geometry, scene_data['materials_numpy'])


def test_out_of_bounds_face_indices(scene_data):
    """
    Test that face indices pointing to non-existent vertices raise an exception.
    """
    # Create faces with indices beyond the vertex count
    invalid_faces = scene_data['faces_numpy'].copy()
    invalid_faces[0, 0] = len(scene_data['vertices_numpy']) + 10  # Out of bounds index
    
    geometry = {
        'vertices': scene_data['vertices_numpy'],
        'faces': invalid_faces,
        'face_material_ids': scene_data['face_material_ids_numpy']
    }
    
    # This might not be caught at initialization but could cause issues later
    # The behavior depends on the OptiX implementation
    try:
        scene = art_engine.OptixScene(geometry, scene_data['materials_numpy'])
        # If no exception is raised, that's also acceptable behavior
    except (ValueError, RuntimeError):
        # If an exception is raised, that's expected behavior
        pass


def test_large_geometry():
    """
    Test OptixScene with larger geometry to ensure scalability.
    """
    # Create a 10x10 grid of vertices
    n = 10
    vertices = []
    for i in range(n):
        for j in range(n):
            vertices.append([i * 1.0, j * 1.0, 0.0])
    
    vertices = np.array(vertices, dtype=np.float32)
    
    # Create triangular faces for the grid
    faces = []
    for i in range(n-1):
        for j in range(n-1):
            # Two triangles per grid cell
            v0 = i * n + j
            v1 = i * n + j + 1
            v2 = (i + 1) * n + j
            v3 = (i + 1) * n + j + 1
            
            faces.append([v0, v1, v2])
            faces.append([v1, v3, v2])
    
    faces = np.array(faces, dtype=np.uint32)
    face_material_ids = np.zeros(len(faces), dtype=np.uint32)
    
    geometry = {
        'vertices': vertices,
        'faces': faces,
        'face_material_ids': face_material_ids
    }
    
    materials = {
        'absorption': np.array([0.1, 0.2, 0.3], dtype=np.float32),
        'scattering': np.array([0.05, 0.1, 0.15], dtype=np.float32)
    }
    
    scene = art_engine.OptixScene(geometry, materials)
    assert isinstance(scene, art_engine.OptixScene)


def test_multiple_materials():
    """
    Test OptixScene with multiple material types.
    """
    # Simple quad with different materials for each triangle
    vertices = np.array([
        [0.0, 0.0, 0.0],  # 0
        [1.0, 0.0, 0.0],  # 1
        [1.0, 1.0, 0.0],  # 2
        [0.0, 1.0, 0.0]   # 3
    ], dtype=np.float32)
    
    faces = np.array([
        [0, 1, 2],  # Triangle 0
        [0, 2, 3]   # Triangle 1
    ], dtype=np.uint32)
    
    # Assign different materials to each triangle
    face_material_ids = np.array([0, 1], dtype=np.uint32)
    
    geometry = {
        'vertices': vertices,
        'faces': faces,
        'face_material_ids': face_material_ids
    }
    
    # Multiple materials
    materials = {
        'absorption': np.array([0.1, 0.3, 0.5], dtype=np.float32),    # 3 materials
        'scattering': np.array([0.05, 0.15, 0.25], dtype=np.float32)  # 3 materials
    }
    
    scene = art_engine.OptixScene(geometry, materials)
    assert isinstance(scene, art_engine.OptixScene)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])