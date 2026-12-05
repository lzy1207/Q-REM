import unittest

import torch

from qrem.quantum import QuantumConditioner


class QuantumConditionerTest(unittest.TestCase):
    def test_expectations_shape_bounds_and_gradient(self):
        module = QuantumConditioner(10, 8, qubits=4, layers=2, hidden_dim=16, output_hidden_dim=12)
        condition = torch.randn(3, 10, requires_grad=True)
        features = module.expectation_features(condition)
        self.assertEqual(tuple(features.shape), (3, 8))
        self.assertTrue(torch.all(features <= 1.00001))
        self.assertTrue(torch.all(features >= -1.00001))
        output = module(condition)
        output.square().mean().backward()
        self.assertIsNotNone(condition.grad)
        self.assertTrue(torch.isfinite(condition.grad).all())


if __name__ == "__main__":
    unittest.main()
