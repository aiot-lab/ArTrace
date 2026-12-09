import torch
from typing import Callable, Optional, List
from constants import Z_AIR, EPS, FREQ_BAND
from utils import interp1d

class AcousticMaterial:
    
    def __init__(self, material_name: str,
                 absorption_coeff: List[float], # [f0, a0, f1, a1, ...]
                 diffusion_coeff: List[float], # [f0, d0, f1, d1, ...]
                 density: Optional[float]=None,
                 speed: Optional[float]=None,
                 damping: Optional[List[float]]=None, # [f0, eta0, f1, eta1, ...]
                 scattering_pattern: Optional[Callable]=None,
                 labels: Optional[List[str]]=None,
                 freq_bands: Optional[List[float]]=None,
                 dtype=torch.complex64):
        if dtype not in [torch.complex64, torch.complex128]:
            raise ValueError(f"Invalid dtype: {dtype}")
        
        self._dtype = dtype
        self._rtype = torch.float32 if dtype == torch.complex64 else torch.float64
        
        if not isinstance(material_name, str):
            raise TypeError(f"Invalid material name: {material_name}, it must be a string.")
        self._name = material_name
        
        self.scattering_pattern = scattering_pattern
        
        for name, coeff_list in [('absorption_coeff', absorption_coeff), 
                                 ('diffusion_coeff', diffusion_coeff), 
                                 ('damping', damping)]:
            if coeff_list is not None and len(coeff_list) % 2 != 0:
                raise ValueError(f"{name} must have an even number of elements. [f0, v0, f1, v1, ...]")

        self._simplify_by_absorption = False
        if density is not None and speed is not None and damping is not None:
            self._density = density
            self._speed = speed # this is the speed of sound in the material
            self._damping_freqs = torch.tensor(damping[::2], dtype=self._rtype)
            self._damping_values = torch.tensor(damping[1::2], dtype=self._rtype)
            
            self._damping_interp_func = interp1d(
                self._damping_freqs,
                self._damping_values,
                kind="linear",
                bounds_error=False,
                fill_value="extrapolate"
            )
        else:
            self._simplify_by_absorption = True
        
        
        self._absorption_freqs = torch.tensor(absorption_coeff[::2], dtype=self._rtype)
        self._absorption_values = torch.tensor(absorption_coeff[1::2], dtype=self._rtype)
        self._diffusion_freqs = torch.tensor(diffusion_coeff[::2], dtype=self._rtype)
        self._diffusion_values = torch.tensor(diffusion_coeff[1::2], dtype=self._rtype)
        
        self._absorption_interp_func = interp1d(
            self._absorption_freqs,
            self._absorption_values,
            kind="linear",
            bounds_error=False,
            fill_value="extrapolate"
        )
        
        
        self._diffusion_interp_func = interp1d(
            self._diffusion_freqs,
            self._diffusion_values,
            kind="linear",
            bounds_error=False,
            fill_value="extrapolate"
        )
        
        if freq_bands is not None:
            self.freq_bands = torch.tensor(freq_bands, dtype=self._rtype)
        else:
            self.freq_bands = torch.tensor(FREQ_BAND, dtype=self._rtype)
        
        self._labels = labels
        
        # record the objects using the material
        self._objects_using = set()
        
        
        
        
    def __repr__(self):
        return f"AcousticMaterial(name={self._name}"
    
    # #########################################################
    # Properties
    # #########################################################
    
    @property
    def use_counter(self):
        return len(self._objects_using)
    
    @property
    def is_used(self):
        return self.use_counter > 0
    
    @property
    def using_objects(self):
        return torch.tensor(tuple(self._objects_using), dtype=torch.int32)
    
    @property
    def absorption_coeff(self):
        return self.get_absorption_coeff(self.freq_bands)
    
    @property
    def diffusion_coeff(self):
        return self.get_diffusion_coeff(self.freq_bands)
    
    @property
    def complex_reflection_coeff(self):
        return self.get_complex_reflection_coeff(self.freq_bands)
    
    @property
    def labels(self):
        return self._labels
    
    @labels.setter
    def labels(self, labels: List[str]):
        self._labels = labels
    
    @property
    def name(self):
        return self._name
    
    @name.setter
    def name(self, name: str):
        self._name = name
    
    
    def get_absorption_coeff(self, freqs: torch.Tensor):
        return self._absorption_interp_func(freqs)
    

    def get_diffusion_coeff(self, freqs: torch.Tensor):
        return self._diffusion_interp_func(freqs)
    
    def get_complex_reflection_coeff(self, freqs: torch.Tensor):
        if not self._simplify_by_absorption:
            eta = self._damping_interp_func(freqs)
            
            c_real = self._speed * torch.ones_like(eta)
            c_imag = eta * self._speed
            
            rho = torch.tensor(self._density, dtype=self._rtype)
            Z_material = torch.complex(c_real, c_imag) * rho
            Z_air = torch.tensor(Z_AIR, dtype=self._rtype)
            Z_air_complex = torch.complex(Z_air, torch.zeros_like(Z_air))
            
            numerator = Z_material - Z_air_complex
            denominator = Z_material + Z_air_complex
            gamma = numerator / (denominator + EPS)
        else:
            gamma = 1 - self.get_absorption_coeff(freqs)
            gamma = torch.complex(gamma, torch.zeros_like(gamma))
        gamma = gamma.to(self._dtype)
        
        return gamma    
    
    def add_object(self, object_id):
        self._objects_using.add(object_id)
    
    def discard_object(self, object_id):
        self._objects_using.discard(object_id)
        
    def assign(self, other):
        """
        Assigns the acoustic properties of another AcousticMaterial to this one,
        preserving the material's name and its list of using objects.
        """
        if not isinstance(other, AcousticMaterial):
            raise TypeError(f"Invalid acoustic material: {other}, it must be an AcousticMaterial object.")

        if self._dtype != other._dtype:
            raise TypeError("Cannot assign from a material with a different dtype.")

        # Copy acoustic behaviour properties
        self.scattering_pattern = other.scattering_pattern
        self._simplify_by_absorption = other._simplify_by_absorption
        
        # Copy raw data for the impedance model if used by the source material
        if not other._simplify_by_absorption:
            self._density = other._density
            self._speed = other._speed
            self._damping_freqs = other._damping_freqs
            self._damping_values = other._damping_values
            self._damping_interp_func = other._damping_interp_func
        else: # Ensure the target does not retain old impedance data if source is simple
            self._density = None
            self._speed = None
            self._damping_freqs = None
            self._damping_values = None
            self._damping_interp_func = None

        # Copy raw absorption and diffusion data points
        self._absorption_freqs = other._absorption_freqs
        self._absorption_values = other._absorption_values
        self._diffusion_freqs = other._diffusion_freqs
        self._diffusion_values = other._diffusion_values
        
        # Copy the interpolation functions created from the raw data
        self._absorption_interp_func = other._absorption_interp_func
        self._diffusion_interp_func = other._diffusion_interp_func
