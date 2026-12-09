import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import unittest
import torch
from transmitter import Transmitter
from receiver import Receiver
from scene import Scene
from constants import PI, FREQ_BAND, SPEED_OF_SOUND
from acoustic_material import AcousticMaterial

class TestSceneInitialization(unittest.TestCase):
    def setUp(self):
        self.scene_path = os.path.join(os.path.dirname(__file__), "../examples/box/box.xml")

    def test_successful_initialization(self):
        """Tests if the scene is initialized correctly with default values."""
        scene = Scene(self.scene_path, dtype=torch.complex64)
        
        # Check frequency, wavelength, and wavenumber
        default_freq = torch.tensor(FREQ_BAND[len(FREQ_BAND) // 2], dtype=torch.float32)
        self.assertTrue(torch.equal(scene.frequency, default_freq))
        
        expected_wavelength = (SPEED_OF_SOUND / default_freq).to(torch.float32)
        self.assertTrue(torch.allclose(scene.wavelength, expected_wavelength))
        
        expected_wavenumber = (2 * PI / expected_wavelength).to(torch.float32)
        self.assertTrue(torch.allclose(scene.wavenumber, expected_wavenumber))

        # Check initial empty states
        self.assertIsNone(scene.tx_array)
        self.assertIsNone(scene.rx_array)
        self.assertEqual(scene.transmitters, {})
        self.assertEqual(scene.receivers, {})
        self.assertEqual(scene.cameras, {})
        self.assertEqual(scene.scene_objects, {})
        
        # Check that mitsuba scene is loaded
        self.assertIsNotNone(scene.scene)
        self.assertGreater(len(scene.scene_params), 0)

    def test_initialization_file_not_found(self):
        """Tests that FileNotFoundError is raised for a non-existent scene file."""
        invalid_path = "/tmp/non_existent_scene.xml"
        with self.assertRaises(FileNotFoundError):
            Scene(invalid_path, dtype=torch.complex64)

    def test_initialization_with_invalid_dtype(self):
        """Tests that ValueError is raised for an invalid dtype."""
        with self.assertRaises(ValueError):
            Scene(self.scene_path, dtype=torch.float32)


class TestScenePropertiesAndMethods(unittest.TestCase):
    def setUp(self):
        """Set up a scene and some components for testing."""
        scene_path = os.path.join(os.path.dirname(__file__), "../examples/box/box.xml")
        self.scene = Scene(scene_path, dtype=torch.complex64)
        self.tx = Transmitter(device_name="test_tx", position=[0., 0., 0.])
        self.rx = Receiver(device_name="test_rx", position=[1., 1., 1.])
        self.mat = AcousticMaterial(material_name="test_mat", 
                                    absorption_coeff=[100, 0.1, 1000, 0.5], 
                                    diffusion_coeff=[100, 0.1, 1000, 0.5])

    def test_frequency_setter(self):
        """Tests the frequency property setter."""
        # Test with a float
        new_freq_float = 1000.0
        self.scene.frequency = new_freq_float
        self.assertTrue(torch.equal(self.scene.frequency, torch.tensor(new_freq_float, dtype=self.scene.rdtype)))
        self.assertTrue(torch.allclose(self.scene.wavelength, torch.tensor(SPEED_OF_SOUND / new_freq_float, dtype=self.scene.rdtype)))

        # Test with a tensor
        new_freq_tensor = torch.tensor([1000.0, 2000.0], dtype=self.scene.rdtype)
        self.scene.frequency = new_freq_tensor
        self.assertTrue(torch.equal(self.scene.frequency, new_freq_tensor))

        # Test with invalid values
        with self.assertRaises(ValueError):
            self.scene.frequency = -100.0
        with self.assertRaises(ValueError):
            self.scene.frequency = torch.tensor([-100.0, 200.0])

    def test_read_only_properties(self):
        """Tests read-only properties for correct values and types."""
        self.assertIsInstance(self.scene.wavelength, torch.Tensor)
        self.assertIsInstance(self.scene.wavenumber, torch.Tensor)
        self.assertEqual(self.scene.dtype, torch.complex64)
        self.assertEqual(self.scene.rdtype, torch.float32)
        self.assertIsInstance(self.scene.size, torch.Tensor)
        self.assertIsInstance(self.scene.center, torch.Tensor)

    def test_tx_rx_array_properties(self):
        """Tests the getter and setter for tx_array and rx_array."""
        mock_tx_array = "mock_tx_array"
        mock_rx_array = "mock_rx_array"
        self.scene.tx_array = mock_tx_array
        self.scene.rx_array = mock_rx_array
        self.assertEqual(self.scene.tx_array, mock_tx_array)
        self.assertEqual(self.scene.rx_array, mock_rx_array)

    def test_add_and_get(self):
        """Tests adding and getting items from the scene."""
        self.scene.add(self.tx)
        self.scene.add(self.rx)
        self.scene.add(self.mat)

        self.assertIs(self.scene.get("test_tx"), self.tx)
        self.assertIn("test_tx", self.scene.transmitters)
        self.assertIs(self.tx.scene, self.scene)

        self.assertIs(self.scene.get("test_rx"), self.rx)
        self.assertIn("test_rx", self.scene.receivers)
        self.assertIs(self.rx.scene, self.scene)

        self.assertIs(self.scene.get("test_mat"), self.mat)
        self.assertIn("test_mat", self.scene.materials)

    def test_add_duplicate_name(self):
        """Tests that adding an item with a duplicate name raises ValueError."""
        self.scene.add(self.tx)
        new_tx = Transmitter(device_name="test_tx", position=[2., 2., 2.])
        with self.assertRaises(ValueError):
            self.scene.add(new_tx)

    def test_add_invalid_type(self):
        """Tests that adding an invalid item type raises ValueError."""
        with self.assertRaises(ValueError):
            self.scene.add("a_string")
        with self.assertRaises(ValueError):
            self.scene.add(123)

    def test_remove(self):
        """Tests removing items from the scene."""
        self.scene.add(self.tx)
        self.scene.add(self.rx)
        self.scene.add(self.mat)

        self.scene.remove("test_tx")
        self.assertIsNone(self.scene.get("test_tx"))
        self.assertNotIn("test_tx", self.scene.transmitters)

        self.scene.remove("test_rx")
        self.assertIsNone(self.scene.get("test_rx"))
        self.assertNotIn("test_rx", self.scene.receivers)

        self.scene.remove("test_mat")
        self.assertIsNone(self.scene.get("test_mat"))
        self.assertNotIn("test_mat", self.scene.materials)

    def test_remove_non_existent(self):
        """Tests that removing a non-existent item does not raise an error."""
        try:
            self.scene.remove("non_existent_item")
        except Exception as e:
            self.fail(f"Removing a non-existent item raised an exception: {e}")

    def test_remove_used_material(self):
        """Tests that removing a used material raises a ValueError."""
        self.scene.add(self.mat)
        self.mat.add_object(1)
        self.assertTrue(self.mat.is_used)
        with self.assertRaises(ValueError):
            self.scene.remove("test_mat")
    
    def test_instantiate_material(self):
        """Tests the instantiation of materials from a list."""
        mat1 = AcousticMaterial(material_name="mat1", absorption_coeff=[100, 0.2], diffusion_coeff=[100, 0.2])
        mat2 = AcousticMaterial(material_name="mat2", absorption_coeff=[100, 0.3], diffusion_coeff=[100, 0.3])
        materials_list = [mat1, mat2]
        
        self.scene.instantiate_material(materials_list)
        
        self.assertIn("mat1", self.scene.materials)
        self.assertIn("mat2", self.scene.materials)
        self.assertIs(self.scene.get("mat1"), mat1)

        with self.assertRaises(ValueError):
            self.scene.instantiate_material([])
        
        with self.assertRaises(ValueError):
            self.scene.instantiate_material("not a list")


class TestSceneStaticMethods(unittest.TestCase):
    def test_get_wavelength_from_fc(self):
        """Tests the static method for calculating wavelength."""
        f = 1000.0
        c = 343.0
        self.assertAlmostEqual(Scene.get_wavelength_from_fc(f, c), 0.343)

        f_tensor = torch.tensor([1000.0, 2000.0])
        c_tensor = torch.tensor([343.0, 343.0])
        expected = torch.tensor([0.343, 0.1715])
        self.assertTrue(torch.allclose(Scene.get_wavelength_from_fc(f_tensor, c_tensor), expected))

    def test_get_wavenumber_from_wl(self):
        """Tests the static method for calculating wavenumber."""
        wl = 0.343
        self.assertAlmostEqual(Scene.get_wavenumber_from_wl(wl), 2 * PI / wl)
        
        wl_tensor = torch.tensor([0.343, 0.1715])
        expected = torch.tensor([2 * PI / 0.343, 2 * PI / 0.1715])
        self.assertTrue(torch.allclose(Scene.get_wavenumber_from_wl(wl_tensor), expected))


if __name__ == '__main__':
    unittest.main()