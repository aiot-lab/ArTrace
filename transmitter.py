import torch
from acoustic_device import AcousticDevice


class Transmitter(AcousticDevice):
    r"""
    Class that defines the transmitter (speaker) device.
    
    Parameters
    ----------
    device_name : str
        Name of the device.
    position : 3-element float tensor, optional
        Position of the device.
    orientation : 3-element float tensor, optional
        Orientation of the device.
    look_at : 3-element float | None, optional
        Look at the device.
    color : 3-element float tensor, optional
        Color of the device.
    dtype : torch.dtype, optional
        Data type of the device.
    """
    
    def __init__(self,  
                 device_name: str, 
                 position=None, 
                 orientation=None, 
                 look_at=None, 
                 color=(0., 0., 0.), 
                 dtype=torch.complex64,):
        super().__init__(device_name, position, orientation, look_at, color, dtype)