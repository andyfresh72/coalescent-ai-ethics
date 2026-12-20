import unittest
import torch

class TestCoalescentDipoleAI(unittest.TestCase):

    def test_dipole_invariant_conservation(self):
        """Verify that A * Pi = zeta0^2 is strictly preserved."""
        zeta0 = 1.0
        A = torch.tensor([2.0, 4.0, 0.5])
        Pi = zeta0**2 / A
        invariant = A * Pi
        torch.testing.assert_close(invariant, torch.ones_like(A) * (zeta0**2))

    def test_bach_opacity_spike_under_attack(self):
        """Verify that an asymmetric predatory attack (A >= 2*zeta0) forces Bach Opacity >= 1.0."""
        zeta0 = 1.0
        A_predatory = torch.tensor([2.5, 5.0, 10.0])
        Pi_forced = zeta0**2 / A_predatory
        
        # Bach Opacity W_mu_nu calculation
        diff = A_predatory - Pi_forced
        opacity = torch.where(A_predatory > Pi_forced, diff / zeta0, torch.zeros_like(diff))
        
        self.assertTrue((opacity >= 1.0).all(), "Bach opacity failed to spike under asymmetric attack!")

if __name__ == '__main__':
    unittest.main()
