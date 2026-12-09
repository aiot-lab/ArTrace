import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import unittest
import torch
from transmitter import Transmitter
from receiver import Receiver


class TestDevice(unittest.TestCase):
    def test_transmitter(self):
        transmitter = Transmitter("transmitter", position=[0.0, 0.0, 0.0], orientation=[0.0, 0.0, 0.0], color=[0.0, 0.0, 0.0], dtype=torch.complex64)
        self.assertEqual(transmitter.name, "transmitter")
        self.assertTrue(torch.allclose(transmitter.position, torch.tensor([0.0, 0.0, 0.0])))
        self.assertTrue(torch.allclose(transmitter.orientation, torch.tensor([0.0, 0.0, 0.0])))
        self.assertTrue(torch.allclose(transmitter.color, torch.tensor([0.0, 0.0, 0.0])))
        
    def test_receiver(self):
        receiver = Receiver("receiver", position=[0.0, 0.0, 0.0], orientation=[0.0, 0.0, 0.0], color=[0.0, 0.0, 0.0], dtype=torch.complex64)
        self.assertEqual(receiver.name, "receiver")
        self.assertTrue(torch.allclose(receiver.position, torch.tensor([0.0, 0.0, 0.0])))
        self.assertTrue(torch.allclose(receiver.orientation, torch.tensor([0.0, 0.0, 0.0])))
        self.assertTrue(torch.allclose(receiver.color, torch.tensor([0.0, 0.0, 0.0])))
