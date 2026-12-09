import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import unittest
import torch
from acoustic_material import AcousticMaterial

class TestAcousticMaterial(unittest.TestCase):
    def setUp(self):
        """Set up two materials for testing: one with full parameters, one simplified."""
        self.absorption_data = [100., 0.1, 200., 0.2, 500., 0.5]
        self.diffusion_data = [100., 0.1, 500., 0.9]
        self.damping_data = [100., 0.05, 500., 0.01]
        
        # A material with all parameters specified for testing the complex impedance model.
        self.full_material = AcousticMaterial(
            material_name="Concrete",
            absorption_coeff=self.absorption_data,
            diffusion_coeff=self.diffusion_data,
            density=2400.,
            speed=4000.,
            damping=self.damping_data,
            dtype=torch.complex64
        )
        
        # A simplified material that only uses absorption coefficients.
        self.simple_material = AcousticMaterial(
            material_name="Acoustic Foam",
            absorption_coeff=self.absorption_data,
            diffusion_coeff=self.diffusion_data,
            dtype=torch.complex64
        )

    def test_initialization(self):
        """Test if the material properties are initialized correctly."""
        self.assertEqual(self.full_material._name, "Concrete")
        self.assertFalse(self.full_material._simplify_by_absorption)
        
        self.assertEqual(self.simple_material._name, "Acoustic Foam")
        self.assertTrue(self.simple_material._simplify_by_absorption)

        # Check if tensors are created with correct values
        self.assertTrue(torch.equal(self.full_material._absorption_freqs, torch.tensor([100., 200., 500.], dtype=torch.complex64)))
        self.assertTrue(torch.equal(self.full_material._absorption_values, torch.tensor([0.1, 0.2, 0.5], dtype=torch.complex64)))

    def test_invalid_name(self):
        with self.assertRaises(TypeError):
            AcousticMaterial(material_name=123, absorption_coeff=self.absorption_data, diffusion_coeff=self.diffusion_data, dtype=torch.complex64)
    
    def test_invalid_dtype(self):
        with self.assertRaises(ValueError):
            AcousticMaterial(material_name="Concrete", absorption_coeff=self.absorption_data, diffusion_coeff=self.diffusion_data, dtype=torch.float32)
    
    def test_invalid_list_input(self):
        """Test if an error is raised for coefficient lists with odd lengths."""
        with self.assertRaisesRegex(ValueError, "absorption_coeff must have an even number of elements"):
            AcousticMaterial("Test", absorption_coeff=[100, 0.1, 200], diffusion_coeff=self.diffusion_data)

    def test_interpolation_on_bounds(self):
        """Test interpolation exactly at the defined frequency points."""
        freqs = torch.tensor([100., 200., 500.])
        expected_abs = torch.tensor([0.1, 0.2, 0.5])
        result_abs = self.simple_material.get_absorption_coeff(freqs)
        torch.testing.assert_close(result_abs.real, expected_abs)

    def test_interpolation_in_bounds(self):
        """Test interpolation for frequencies within the defined range."""
        freqs = torch.tensor([150., 350.]) # Mid-points
        
        # Expected for absorption: 150 is halfway between 100 (0.1) and 200 (0.2) -> 0.15
        # 350 is halfway between 200 (0.2) and 500 (0.5) -> 0.35
        expected_abs = torch.tensor([0.15, 0.35])
        result_abs = self.simple_material.get_absorption_coeff(freqs)
        torch.testing.assert_close(result_abs.real, expected_abs)

        # Expected for diffusion: 300 is halfway between 100 (0.1) and 500 (0.9) -> 0.5
        freqs_diff = torch.tensor([300.])
        expected_diff = torch.tensor([0.5])
        result_diff = self.simple_material.get_diffusion_coeff(freqs_diff)
        torch.testing.assert_close(result_diff.real, expected_diff)

    def test_interpolation_out_of_bounds(self):
        """Test behavior for frequencies outside the interpolation range (extrapolation)."""
        freqs = torch.tensor([50., 1000.]) # Below min and above max
        
        # The underlying interp1d extrapolates, so we calculate the expected slope.
        # Absorption slope at the start: (0.2-0.1)/(200-100) = 0.001
        # Value at 50Hz: 0.1 - (100-50)*0.001 = 0.05
        # Absorption slope at the end: (0.5-0.2)/(500-200) = 0.001
        # Value at 1000Hz: 0.5 + (1000-500)*0.001 = 1.0
        expected_abs = torch.tensor([0.05, 1.0])
        result_abs = self.simple_material.get_absorption_coeff(freqs)
        torch.testing.assert_close(result_abs.real, expected_abs)

    def test_object_tracking(self):
        """Test the logic for adding, discarding, and tracking object usage."""
        material = AcousticMaterial("test", self.absorption_data, self.diffusion_data)
        self.assertEqual(material.use_counter, 0)
        self.assertFalse(material.is_used)

        material.add_object(101)
        material.add_object(202)
        self.assertEqual(material.use_counter, 2)
        self.assertTrue(material.is_used)
        
        # Adding a duplicate should not change the count
        material.add_object(101)
        self.assertEqual(material.use_counter, 2)
        
        # Check if the returned tensor of users is correct
        using_objs = material.using_objects
        self.assertEqual(len(using_objs), 2)
        self.assertIn(101, using_objs)
        self.assertIn(202, using_objs)

        material.discard_object(101)
        self.assertEqual(material.use_counter, 1)
        
        # Discarding a non-existent object should not fail or change the count
        material.discard_object(999)
        self.assertEqual(material.use_counter, 1)

        material.discard_object(202)
        self.assertEqual(material.use_counter, 0)
        self.assertFalse(material.is_used)

    def test_simplified_reflection_model(self):
        """Test the reflection coefficient calculation when no density/speed/damping is provided."""
        freqs = torch.tensor([150., 350.])
        
        # For the simplified model, gamma = 1 - absorption_coeff
        absorption = self.simple_material.get_absorption_coeff(freqs)
        expected_gamma = torch.complex(1 - absorption.real, torch.zeros_like(absorption.real))
        
        result_gamma = self.simple_material.get_complex_reflection_coeff(freqs)
        
        torch.testing.assert_close(result_gamma, expected_gamma)

    def test_full_reflection_model(self):
        """Test the complex reflection coefficient for the full impedance model."""
        from constants import Z_AIR, EPS
        freqs = torch.tensor([300.]) # A point between damping frequencies
        
        # 1. Manually calculate expected damping (eta)
        # It's halfway between 100 (0.05) and 500 (0.01)
        # Slope = (0.01 - 0.05) / (500 - 100) = -0.0001
        # Value at 300 = 0.05 + (300 - 100) * -0.0001 = 0.03
        eta = 0.03

        # 2. Manually calculate material impedance Z_material
        speed = self.full_material._speed
        density = self.full_material._density
        c_complex = torch.complex(torch.tensor(speed), torch.tensor(eta * speed))
        z_material = c_complex * density

        # 3. Manually calculate reflection coefficient gamma
        z_air_complex = torch.complex(torch.tensor(Z_AIR), torch.tensor(0.))
        expected_gamma = (z_material - z_air_complex) / (z_material + z_air_complex + EPS)
        
        result_gamma = self.full_material.get_complex_reflection_coeff(freqs)
        
        torch.testing.assert_close(result_gamma[0], expected_gamma)


    def test_assign_method(self):
        """Test the assign method to ensure it copies properties correctly."""
        # Create a source material with different properties
        source_absorption = [100., 0.9, 200., 0.8]
        source_diffusion = [100., 0.8, 200., 0.7]
        source_material = AcousticMaterial(
            material_name="SourceMaterial",
            absorption_coeff=source_absorption,
            diffusion_coeff=source_diffusion
        )
        
        # Create a target material and add an object user to it
        target_material = AcousticMaterial(
            material_name="TargetMaterial",
            absorption_coeff=self.absorption_data,
            diffusion_coeff=self.diffusion_data
        )
        target_material.add_object(555)

        # Keep track of the original object users and name
        original_users = target_material._objects_using
        original_name = target_material._name
        
        # Perform the assignment
        target_material.assign(source_material)
        
        # --- Verification ---
        # 1. Check that metadata (name, users) was NOT copied
        self.assertEqual(target_material._name, original_name)
        self.assertIs(target_material._objects_using, original_users)
        self.assertEqual(target_material.use_counter, 1)
        self.assertIn(555, target_material._objects_using)
        
        # 2. Check if the underlying raw data tensors were copied
        self.assertTrue(torch.equal(target_material._absorption_values, source_material._absorption_values))
        self.assertTrue(torch.equal(target_material._diffusion_values, source_material._diffusion_values))
        
        # 3. Check if the computed coefficients are now the same as the source, confirming the logic works
        freqs = torch.tensor([150.0])
        self.assertAlmostEqual(
            target_material.get_absorption_coeff(freqs).item(),
            source_material.get_absorption_coeff(freqs).item()
        )

