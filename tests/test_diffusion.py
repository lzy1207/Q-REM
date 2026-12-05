import unittest

import torch

from qrem.diffusion import DiffusionSchedule


class DiffusionTest(unittest.TestCase):
    def test_noise_roundtrip_with_known_noise(self):
        schedule = DiffusionSchedule(20)
        clean = torch.randn(2, 4, 4, 4)
        noise = torch.randn_like(clean)
        time = torch.tensor([0, 10])
        noisy = schedule.q_sample(clean, time, noise)
        recovered = schedule.predict_clean(noisy, time, noise)
        self.assertTrue(torch.allclose(clean, recovered, atol=2e-5, rtol=2e-5))


if __name__ == "__main__":
    unittest.main()
