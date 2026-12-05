import unittest

import torch

from qrem.physics import radial_propagation_loss
from qrem.preprocessing import PreprocessingState, log_distance_prior


class PhysicsTest(unittest.TestCase):
    def test_log_distance_prior_is_monotone(self):
        state = PreprocessingState(-50.0, 10.0, -30.0, 2.0, 1.0, 1.0, 100)
        prior = log_distance_prior(torch.tensor([[0.0, 0.0]]), 8, 8, torch.tensor([1.0]), state)
        self.assertGreater(float(prior[0, 0, 0, 0]), float(prior[0, 0, 7, 7]))

    def test_decreasing_radial_map_has_zero_hinge(self):
        yy, xx = torch.meshgrid(torch.arange(16.0), torch.arange(16.0), indexing="ij")
        value = -torch.sqrt((xx - 8.0) ** 2 + (yy - 8.0) ** 2)[None, None]
        loss = radial_propagation_loss(
            value,
            torch.ones_like(value),
            torch.tensor([[8.0, 8.0]]),
            bins=4,
            min_pixels=1,
            margin_db=0.0,
        )
        self.assertLess(float(loss), 1e-6)


if __name__ == "__main__":
    unittest.main()
