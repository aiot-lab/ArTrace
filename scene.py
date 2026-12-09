import os
import torch
import mitsuba as mi
from object import Object
from constants import PI, SPEED_OF_SOUND, FREQ_BAND
from typing import List
from loguru import logger
from material_db import read_material_db, register_material
from transmitter import Transmitter
from receiver import Receiver
from acoustic_material import AcousticMaterial

class Scene:
    
    
    # _instance = None
    # Set the default frequency band to the middle value of FREQ_BAND
    _DEFAULT_FREQUENCY_BAND = FREQ_BAND[len(FREQ_BAND) // 2]
    _DEFAULT_SPEED = SPEED_OF_SOUND
    
    # > Singleton pattern
    # Remove it for dynamic scene
    # def __new__(cls, *args, **kwargs):
    #     if cls._instance is None:
    #         instance = object.__new__(cls)
            
    #         # Transmitters and receivers
    #         instance._transmitters = {}
    #         instance._receivers = {}
            
    #         # Cameras
    #         instance._cameras = {}
            
    #         # Transmit array
    #         instance._tx_array = None
            
    #         # Receive array
    #         instance._rx_array = None
            
    #         # Materials
    #         instance._materials = {}
            
    #         # Scene objects
    #         instance._scene_objects = {}
            
    #         cls._instance = instance
    #         cls._instance._material_callable = None
    #         cls._instance._scanttering_pattern_callable = None
    #     return cls._instance
    
    def __init__(self, env_filename, dtype = torch.complex64):
        if dtype not in [torch.complex64, torch.complex128]:
            raise ValueError("dtype must be either torch.complex64 or torch.complex128")
        
        self._dtype = dtype
        self._rdtype = torch.float32 if dtype == torch.complex64 else torch.float64
        
        # self._clear() # overwrite the scene
        
        self._init_everything()
        
       
        # self.set_itu_materials(self._dtype)
        # print(f"Environment file: {env_filename}")
        if not os.path.exists(env_filename):
            raise FileNotFoundError(f"Environment file {env_filename} not found")
        # 
        # print(f"Loading scene from {env_filename}")
        self._scene = mi.load_file(env_filename)
        self._scene_params = mi.traverse(self._scene)
        
        # self._solver_paths = self.init_path_solver(self, dtype=dtype)
        
        # self._solver_cm = self.init_power_map_solver(self, solver=self._solver_paths, dtype=dtype)
    
    def _clear(self):
        self._transmitters.clear()
        self._receivers.clear()
        self._cameras.clear()
        self._tx_array = None
        self._rx_array = None
        
    def _init_everything(self):
        # Transmitters and receivers
        self._transmitters = {}
        self._receivers = {}
            
        # Cameras
        self._cameras = {}
            
        # Transmit array
        self._tx_array = None
            
        # Receive array
        self._rx_array = None
            
        # Materials
        self._materials = {}
            
        # Scene objects
        self._scene_objects = {}
        
        # Callables
        self._material_callable = None
        self._scanttering_pattern_callable = None
            
        # Solvers
        self._solver_paths = None
        self._solver_cm = None
        
        
        self._frequency = torch.tensor(self._DEFAULT_FREQUENCY_BAND, dtype=self._rdtype)
        self._speed = torch.tensor(self._DEFAULT_SPEED, dtype=self._rdtype)
        self._wavelength = self.get_wavelength_from_fc(self._frequency, self._speed).to(self._rdtype)
        self._wavenumber = self.get_wavenumber_from_wl(self._wavelength).to(self._rdtype)
        
        _material_db = read_material_db()
        self._materials_list = register_material(_material_db, dtype=self._dtype)
        self.instantiate_material(self._materials_list)
    
    def __repr__(self):
        return f"Scene(frequency={self._frequency[0]}-{self._frequency[-1]}, \
                objects={len(self._scene_objects)}, \
                transmitters={len(self._transmitters)}, \
                receivers={len(self._receivers)}"
    
    # #########################################################
    # Properties and setters
    # #########################################################
            
    @property
    def cameras(self):
        return dict(self._cameras)
    
    @property 
    def frequency(self):
        return self._frequency
    
    @frequency.setter
    def frequency(self, f: torch.Tensor | float):
        if isinstance(f, torch.Tensor):
            if torch.any(f <= 0):
                raise ValueError("frequency must be positive")
            self._frequency = f.to(self._rdtype)
            self._wavelength = self.get_wavelength_from_fc(self._frequency, self._speed).to(self._rdtype)
            self._wavenumber = self.get_wavenumber_from_wl(self._wavelength).to(self._rdtype)
        else:
            if f <= 0:
                raise ValueError("frequency must be positive")
            self._frequency = torch.tensor(f, dtype=self._rdtype)
            self._wavelength = self.get_wavelength_from_fc(self._frequency, self._speed).to(self._rdtype)
            self._wavenumber = self.get_wavenumber_from_wl(self._wavelength).to(self._rdtype)
        
        self.update_mat_frequency()
        
    @staticmethod
    def get_wavelength_from_fc(f, c):
        return c / f
    
    @staticmethod
    def get_wavenumber_from_wl(wl):
        return 2*PI / wl
    
    
    @property
    def wavenumber(self):
        return self._wavenumber
    
    @property
    def wavelength(self):
        return self._wavelength
    
    @property
    def dtype(self):
        return self._dtype
    
    @property
    def rdtype(self):
        return self._rdtype
    
    @property
    def materials(self):
        return dict(self._materials)
    
    @property
    def scene_objects(self):
        return dict(self._scene_objects)
    
    @property
    def tx_array(self):
        return self._tx_array
    
    @tx_array.setter
    def tx_array(self, tx_array):
        # TODO: add instance check
        self._tx_array = tx_array
        
    @property
    def rx_array(self):
        return self._rx_array
    
    @rx_array.setter
    def rx_array(self, rx_array):
        # TODO: add instance check
        self._rx_array = rx_array
    
    @property
    def scene(self):
        return self._scene
    
    @property
    def scene_params(self):
        return self._scene_params
    
    @property 
    def transmitters(self):
        return dict(self._transmitters)
    
    @property
    def receivers(self):
        return dict(self._receivers)
    
    @property
    def size(self):
        return torch.tensor(self._scene.bbox().max - self._scene.bbox().min, dtype=self._rdtype)
    
    @property
    def center(self):
        return torch.tensor(self._scene.bbox().max + self._scene.bbox().min, dtype=self._rdtype)
    
    
    
    def get(self, name):
        if name in self._transmitters:
            return self._transmitters[name]
        if name in self._receivers:
            return self._receivers[name]
        if name in self._materials:
            return self._materials[name]
        if name in self._scene_objects:
            return self._scene_objects[name]
        if name in self._cameras:
            return self._cameras[name]
        return None
        
    
    def add(self, item):
        if (
            (not isinstance(item, Transmitter)) 
        and (not isinstance(item, Receiver)) 
        and (not isinstance(item, AcousticMaterial))):
            
            err_msg = f"The input must be a Transmitter, Receiver, or AcousticMaterial, but got {type(item)}"
            raise ValueError(err_msg)
        
        name = item.name
        s_item = self.get(name)
        if s_item is not None and s_item is not item:
            msg = f"Name {name} already exists, please use a different name"
            raise ValueError(msg)
        
        if isinstance(item, Transmitter):
            self._transmitters[name] = item
            item.scene = self
        elif isinstance(item, Receiver):
            self._receivers[name] = item
            item.scene = self
        elif isinstance(item, AcousticMaterial):
            self._materials[name] = item
            
        
    def remove(self, name):
        if not isinstance(name, str):
            raise ValueError(f"Name must be a string, but got {type(name)}")
        
        item = self.get(name)
        if item is None:
            logger.warning(f"Item {name} not found")
            pass
        elif isinstance(item, Transmitter):
            del self._transmitters[name]
        elif isinstance(item, Receiver):
            del self._receivers[name]
        elif isinstance(item, AcousticMaterial):
            if item.is_used:
                raise ValueError(f"Item {name} is used by at least one object")
            del self._materials[name]
        
    def instantiate_material(self, materials: List[AcousticMaterial]):
        if not isinstance(materials, list):
            raise ValueError(f"Materials must be a list, but got {type(materials)}")
        
        if len(materials) == 0:
            raise ValueError("Materials list is empty")
        
        for material in materials:
            self.add(material)
    
    def update_mat_frequency(self):
        for material in self._materials.values():
            material.freq_bands = self._frequency