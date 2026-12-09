"""
分步调试版本的测试文件
"""


import pytest
import os
import numpy as np
import drjit as dr
import mitsuba as mi
import art_engine
import gc

dr.detail.set_leak_warnings(False)

# 强制使用 LLVM 后端


def test_get_backend_name():
    """
    Tests the C++ backend engine by calling a simple function.
    """
    backend_name = art_engine.get_backend_name()
    assert backend_name == "OptiX + Dr.Jit Backend"
    print(f"Backend name: {backend_name}")

def test_basic_imports():
    """
    测试基本的导入功能
    """
    print("Testing basic imports...")
    print(f"art_engine imported: {art_engine}")
    print(f"numpy version: {np.__version__}")
    print(f"drjit imported: {dr}")
    print(f"mitsuba imported: {mi}")

def test_scene_file_exists():
    """
    测试场景文件是否存在
    """
    scene_path = os.path.join(os.path.dirname(__file__), "../examples/box/box.xml")
    print(f"Looking for scene file at: {scene_path}")
    assert os.path.exists(scene_path), f"Scene file not found: {scene_path}"
    print("Scene file exists!")

def test_mitsuba_scene_loading():
    """
    测试 Mitsuba 场景加载
    """
    mi.set_variant("cuda_ad_rgb")
    MITSUBA_VARIANT = "cuda_ad_rgb"
    dr.set_flag(dr.JitFlag.Debug, True)

    print(f"Mitsuba variant set to: {MITSUBA_VARIANT}")
    print(f"Available variants: {mi.variants()}")
    
    scene_path = os.path.join(os.path.dirname(__file__), "../examples/box/box.xml")
    print(f"Loading scene from: {scene_path}")
    
    try:
        scene = mi.load_file(scene_path)
        print(f"Scene loaded successfully: {scene}")
        print(f"Scene shapes: {len(scene.shapes())}")
        assert scene is not None, "Failed to load scene"
        del scene
    except Exception as e:
        print(f"Failed to load scene: {e}")
        import traceback
        traceback.print_exc()
        raise
    

def test_mesh_extraction():
    """
    测试网格数据提取
    """
    scene_path = os.path.join(os.path.dirname(__file__), "../examples/box/box.xml")
    scene = mi.load_file(scene_path)
    
    print("Extracting mesh data...")
    mesh = scene.shapes()[0]
    print(f"Mesh: {mesh}")
    
    params = mi.traverse(mesh)
    print(f"Mesh parameters keys: {list(params.keys())}")
    
    # 检查关键参数是否存在
    assert 'vertex_positions' in params, "vertex_positions not found in mesh parameters"
    assert 'faces' in params, "faces not found in mesh parameters"
    
    vertices_drjit = params['vertex_positions']
    faces_drjit = params['faces']
    
    print(f"Vertices shape: {dr.shape(vertices_drjit)}")
    print(f"Faces shape: {dr.shape(faces_drjit)}")
    
    del scene, mesh, params
    del vertices_drjit, faces_drjit
    

def test_drjit_to_numpy_conversion():
    """
    测试 DrJIT 到 NumPy 的转换
    """
    scene_path = os.path.join(os.path.dirname(__file__), "../examples/box/box.xml")
    scene = mi.load_file(scene_path)
    mesh = scene.shapes()[0]
    params = mi.traverse(mesh)
    
    vertices_drjit = params['vertex_positions']
    faces_drjit = params['faces']
    
    print("Converting DrJIT arrays to NumPy...")
    
    try:
        vertices_numpy = np.array(vertices_drjit, dtype=np.float32).reshape(-1, 3)
        print(f"Vertices numpy shape: {vertices_numpy.shape}, dtype: {vertices_numpy.dtype}")
        
        faces_numpy = np.array(faces_drjit, dtype=np.uint32).reshape(-1, 3)
        print(f"Faces numpy shape: {faces_numpy.shape}, dtype: {faces_numpy.dtype}")
        
        assert vertices_numpy.shape[1] == 3, "Vertices should have shape (N, 3)"
        assert faces_numpy.shape[1] == 3, "Faces should have shape (M, 3)"
        
        del vertices_numpy, faces_numpy
        
        
    except Exception as e:
        print(f"Conversion failed: {e}")
        import traceback
        traceback.print_exc()
        raise
    del scene, mesh, params
    del vertices_drjit, faces_drjit
    

def test_material_data_creation():
    """
    测试材质数据创建
    """
    scene_path = os.path.join(os.path.dirname(__file__), "../examples/box/box.xml")
    scene = mi.load_file(scene_path)
    mesh = scene.shapes()[0]
    params = mi.traverse(mesh)
    
    faces_drjit = params['faces']
    faces_numpy = np.array(faces_drjit, dtype=np.uint32).reshape(-1, 3)
    
    print("Creating material data...")
    
    n_faces = len(faces_numpy)
    print(f"Number of faces: {n_faces}")
    
    # NumPy 版本
    face_material_ids_numpy = np.zeros(n_faces, dtype=np.uint32)
    print(f"face_material_ids_numpy shape: {face_material_ids_numpy.shape}")
    
    # DrJIT 版本
    face_material_ids_drjit = dr.zeros(dr.cuda.UInt32, n_faces)
    print(f"face_material_ids_drjit shape: {dr.shape(face_material_ids_drjit)}")
    
    # 材质属性
    materials_numpy = {
        'absorption': np.array([0.1, 0.2, 0.3], dtype=np.float32),
        'scattering': np.array([0.05, 0.1, 0.15], dtype=np.float32)
    }
    print(f"materials_numpy: {materials_numpy}")
    
    materials_drjit = {
        'absorption': dr.cuda.Float([0.1, 0.2, 0.3]),
        'scattering': dr.cuda.Float([0.05, 0.1, 0.15])
    }
    print(f"materials_drjit: {materials_drjit}")
    
    assert face_material_ids_numpy.shape == (n_faces,)
    assert dr.shape(face_material_ids_drjit) == (n_faces,)
    assert materials_numpy['absorption'].shape == (3,)
    assert dr.shape(materials_drjit['absorption']) == (3,)
    del face_material_ids_drjit, materials_drjit, scene, mesh, params
    
    

def test_optix_scene_creation_step_by_step():
    """
    逐步测试 OptixScene 创建
    """
    print("=== Step-by-step OptixScene creation test ===")
    
    # 步骤 1: 加载场景
    scene_path = os.path.join(os.path.dirname(__file__), "../examples/box/box.xml")
    scene = mi.load_file(scene_path)
    mesh = scene.shapes()[0]
    params = mi.traverse(mesh)
    
    # 步骤 2: 提取几何数据
    vertices_drjit = params['vertex_positions']
    faces_drjit = params['faces']
    vertices_numpy = np.array(vertices_drjit, dtype=np.float32).reshape(-1, 3)
    faces_numpy = np.array(faces_drjit, dtype=np.uint32).reshape(-1, 3)
    
    # 步骤 3: 创建材质数据
    n_faces = len(faces_numpy)
    face_material_ids_numpy = np.zeros(n_faces, dtype=np.uint32)
    materials_numpy = {
        'absorption': np.array([0.1, 0.2, 0.3], dtype=np.float32),
        'scattering': np.array([0.05, 0.1, 0.15], dtype=np.float32)
    }
    
    # 步骤 4: 准备几何字典
    geometry = {
        'vertices': vertices_numpy,
        'faces': faces_numpy,
        'face_material_ids': face_material_ids_numpy
    }
    
    print("Geometry data prepared:")
    print(f"  vertices: {geometry['vertices'].shape} {geometry['vertices'].dtype}")
    print(f"  faces: {geometry['faces'].shape} {geometry['faces'].dtype}")
    print(f"  face_material_ids: {geometry['face_material_ids'].shape} {geometry['face_material_ids'].dtype}")
    print(f"Materials: {materials_numpy}")
    
    # 步骤 5: 尝试创建 OptixScene
    print("Attempting to create OptixScene...")
    try:
        scene = art_engine.OptixScene(geometry, materials_numpy)
        print(f"OptixScene created successfully: {scene}")
        assert isinstance(scene, art_engine.OptixScene)
        print("Test passed!")
        dr.flush_malloc_cache()
        del scene
        
    except Exception as e:
        print(f"OptixScene creation failed: {e}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == "__main__":
    # 可以单独运行每个测试函数
    print("Running individual tests...")
    
    test_basic_imports()
    test_get_backend_name()
    test_scene_file_exists()
    test_mitsuba_scene_loading()
    test_mesh_extraction()
    test_drjit_to_numpy_conversion()
    test_material_data_creation()
    test_optix_scene_creation_step_by_step()
    
    gc.collect()
    dr.flush_malloc_cache()
    
    print("All tests completed successfully!")