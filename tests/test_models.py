import unittest
from pathlib import Path

import torch

from qrem.config import load_config
from qrem.engine import build_models


class ModelShapeTest(unittest.TestCase):
    def test_smoke_shapes(self):
        root = Path(__file__).resolve().parents[1]
        config = load_config(root / "configs" / "smoke.yaml")
        autoencoder, condition_encoder, unet, _ = build_models(config)
        residual = torch.randn(1, 1, 32, 32)
        latent = autoencoder.encode(residual)
        self.assertEqual(tuple(latent.shape), (1, 4, 4, 4))
        reconstruction = autoencoder.decode(latent)
        self.assertEqual(tuple(reconstruction.shape), tuple(residual.shape))
        scene = torch.randn(1, 3, 32, 32)
        tx = torch.tensor([[12.0, 15.0]])
        spatial, coordinate, global_condition = condition_encoder(scene, tx)
        self.assertEqual(tuple(spatial.shape), (1, 9, 4, 4))
        predicted = unet(
            latent,
            torch.tensor([5]),
            spatial,
            coordinate,
            global_condition,
        )
        self.assertEqual(tuple(predicted.shape), tuple(latent.shape))


if __name__ == "__main__":
    unittest.main()
