import json
from pathlib import Path
from typing import List
import torch
from acoustic_material import AcousticMaterial

material_db_path = str(Path(__file__).resolve().parent / "mp3d_material_config.json")

def read_material_db(material_db_path: str=material_db_path) -> List[dict]:
    with open(material_db_path, "r") as f:
        material_db = json.load(f)["materials"]
    return material_db

def register_material(material_db: List[dict], dtype: torch.dtype=torch.complex64):
    materials = []
    for material in material_db:
        acoustic_material = AcousticMaterial(material["name"], 
                                             material["absorption"], 
                                             material["scattering"],
                                             density=material["density"],
                                             speed=material["speed"],
                                             damping=material["damping"],
                                             scattering_pattern=None,
                                             labels=material["labels"],
                                             dtype=dtype)
        
        materials.append(acoustic_material)
    return materials
        
        
