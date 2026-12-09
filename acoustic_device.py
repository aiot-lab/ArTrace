import torch
from object import Object
from utils import normalize, theta_phi_from_unit_vec
from constants import PI


class AcousticDevice(Object):
    
    def __init__(self, device_name: str,
                    position=None,
                    orientation=(0., 0., 0.),
                    look_at=None,
                    color=None,
                    dtype=torch.complex64,
                    **kwargs
                    ):
        
        if dtype not in [torch.complex64, torch.complex128]:
            raise ValueError("dtype must be either torch.complex64 or torch.complex128")
        
        self._dtype = dtype
        self._rdtype = torch.float32 if dtype == torch.complex64 else torch.float64
        self.color = color
        
        
        
        super().__init__(name=device_name, 
                         position=position, 
                         orientation=orientation, 
                         look_at=look_at, 
                         **kwargs)
        
    @property
    def position(self):
        """Position of the device

        Returns:
            torch.Tensor: Position of the device
        """
        return self._position
    
    @position.setter
    def position(self, new_position):
        """Set the position of the device

        Args:
            position (torch.Tensor): Position of the device
        """
        if isinstance(new_position, torch.Tensor):
            if new_position.dtype != self._rdtype:
                raise TypeError(f"position must have dtype {self._rdtype}")
            self._position = new_position
        else:
            # cast to torch.Tensor
            self._position = torch.tensor(new_position, dtype=self._rdtype)
        
    @property
    def orientation(self):
        """Orientation of the device

        Returns:
            torch.Tensor: Orientation of the device
        """
        return self._orientation
    
    @orientation.setter
    def orientation(self, new_orientation):
        """Set the orientation of the device

        Args:
            orientation (torch.Tensor): Orientation of the device
        """
        if isinstance(new_orientation, torch.Tensor):
            if new_orientation.dtype != self._rdtype:
                raise TypeError(f"orientation must have dtype {self._rdtype}")
            self._orientation = new_orientation
        else:
            # cast to torch.Tensor
            self._orientation = torch.tensor(new_orientation, dtype=self._rdtype)
            

    def look_at(self, target):
        r"""Set the orientation so that x-axis points towards the position.
        
        If the target is a string, then we query it in the scene.
        Else we acquire the coordinates of the target.
        
        Fiven the point :math:`\mathbf{x}\in\mathbb{R}^3`, with spherical angles 
        :math:`\theta` and :math:`\varphi`, the orientation is is
        :math:`(\varphi, \frac{\pi}{2} - \theta, 0.0)`.

        Args:
            target (torch.Tensor or str): Target of the device
        """ 
        
        if isinstance(target, str):
            obj = self.scene.get(target)
            if not isinstance(obj, Object):
                raise ValueError(f"No object with name {target} found in the scene")
            target = obj.position
        elif isinstance(target, Object):
            target = target.position
        else:
            target = torch.tensor(target, dtype=self._rdtype)
            
            if not target.shape[0] == 3:
                raise ValueError(f"target must be a three-element tensor, got {target.shape}")
            
        difference = target - self.position
        difference_norm, _ = normalize(difference)
        theta, phi = theta_phi_from_unit_vec(difference_norm)
        alpha = phi
        beta = theta - PI/2
        gamma = 0.0
        self.orientation = (alpha, beta, gamma)
        
            
    @property
    def color(self):
        """Color of the device

        Returns:
            torch.Tensor: Color of the device
        """
        return self._color
    
    @color.setter
    def color(self, new_color):
        """Set the color of the device  

        Args:
            color (torch.Tensor): Color of the device
        """
        new_color = torch.tensor(new_color, dtype=self._rdtype)
        
        if new_color.ndim != 1 or new_color.shape[0] != 3:
            raise ValueError(f"color must be a 1D tensor of shape (3,), got {new_color.shape}")
        
        if torch.any(new_color < 0.) or torch.any(new_color > 1.):
            raise ValueError("color must be between 0 and 1")
        
        self._color = new_color