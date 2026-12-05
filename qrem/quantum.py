from __future__ import annotations

import math

import torch
from torch import nn


def _ry(theta: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    gate = torch.stack([c, -s, s, c], dim=-1).reshape(-1, 2, 2)
    return gate.to(torch.complex64)


def _rx(theta: torch.Tensor) -> torch.Tensor:
    c = torch.cos(theta / 2).to(torch.complex64)
    s = (-1j * torch.sin(theta / 2)).to(torch.complex64)
    return torch.stack([c, s, s, c], dim=-1).reshape(-1, 2, 2)


def _rz(theta: torch.Tensor) -> torch.Tensor:
    minus = torch.exp((-0.5j * theta).to(torch.complex64))
    plus = torch.exp((0.5j * theta).to(torch.complex64))
    zero = torch.zeros_like(minus)
    return torch.stack([minus, zero, zero, plus], dim=-1).reshape(-1, 2, 2)


def _apply_one_qubit(
    state: torch.Tensor, gate: torch.Tensor, qubit: int, qubits: int
) -> torch.Tensor:
    batch = state.shape[0]
    tensor = state.reshape([batch] + [2] * qubits)
    axis = qubit + 1
    permutation = [0] + [index for index in range(1, qubits + 1) if index != axis] + [axis]
    tensor = tensor.permute(permutation).reshape(batch, -1, 2)
    if gate.shape[0] == 1 and batch != 1:
        gate = gate.expand(batch, -1, -1)
    tensor = torch.einsum("bij,bnj->bni", gate, tensor)
    tensor = tensor.reshape([batch] + [2] * qubits)
    inverse = [permutation.index(index) for index in range(qubits + 1)]
    return tensor.permute(inverse).reshape(batch, 2**qubits)


def _cnot_permutation(qubits: int, control: int, target: int) -> torch.Tensor:
    indices = torch.arange(2**qubits, dtype=torch.long)
    control_bit = qubits - 1 - control
    target_bit = qubits - 1 - target
    active = ((indices >> control_bit) & 1).bool()
    return torch.where(active, indices ^ (1 << target_bit), indices)


class QuantumConditioner(nn.Module):
    """Small differentiable state-vector PQC with data re-uploading."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        qubits: int = 4,
        layers: int = 2,
        hidden_dim: int = 736,
        output_hidden_dim: int = 256,
        shots: int | None = None,
        depolarizing_probability: float = 0.0,
    ) -> None:
        super().__init__()
        if qubits < 2:
            raise ValueError("The cyclic Z/ZZ conditioner needs at least two qubits")
        self.qubits = qubits
        self.layers = layers
        self.shots = shots
        self.depolarizing_probability = depolarizing_probability
        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, qubits),
        )
        self.variational_angles = nn.Parameter(torch.zeros(layers, qubits, 3))
        nn.init.normal_(self.variational_angles, std=0.05)
        self.output_projection = nn.Sequential(
            nn.Linear(2 * qubits, output_hidden_dim),
            nn.SiLU(),
            nn.Linear(output_hidden_dim, output_dim),
        )

        indices = torch.arange(2**qubits, dtype=torch.long)
        z_signs = []
        for qubit in range(qubits):
            bit = (indices >> (qubits - 1 - qubit)) & 1
            z_signs.append(1.0 - 2.0 * bit.float())
        signs = torch.stack(z_signs, dim=0)
        self.register_buffer("z_signs", signs, persistent=False)
        for qubit in range(qubits):
            permutation = _cnot_permutation(qubits, qubit, (qubit + 1) % qubits)
            self.register_buffer(f"cnot_{qubit}", permutation, persistent=False)

    def expectation_features(self, condition: torch.Tensor) -> torch.Tensor:
        batch = condition.shape[0]
        angles = math.pi * torch.tanh(self.input_projection(condition))
        state = torch.zeros(
            batch, 2**self.qubits, device=condition.device, dtype=torch.complex64
        )
        state[:, 0] = 1.0

        for layer in range(self.layers):
            for qubit in range(self.qubits):
                state = _apply_one_qubit(
                    state, _ry(angles[:, qubit]), qubit, self.qubits
                )
                omega = self.variational_angles[layer, qubit]
                state = _apply_one_qubit(state, _rx(omega[0:1]), qubit, self.qubits)
                state = _apply_one_qubit(state, _ry(omega[1:2]), qubit, self.qubits)
                state = _apply_one_qubit(state, _rz(omega[2:3]), qubit, self.qubits)
            for qubit in range(self.qubits):
                state = state.index_select(1, getattr(self, f"cnot_{qubit}"))

        probabilities = state.abs().square()
        z = probabilities @ self.z_signs.T.to(probabilities.dtype)
        zz = torch.stack(
            [z.new_tensor(0.0).expand(batch) for _ in range(self.qubits)], dim=1
        )
        # ZZ must be measured from the joint distribution, not multiplied marginals.
        zz = torch.stack(
            [
                probabilities
                @ (self.z_signs[q] * self.z_signs[(q + 1) % self.qubits]).to(
                    probabilities.dtype
                )
                for q in range(self.qubits)
            ],
            dim=1,
        )
        features = torch.cat([z, zz], dim=1)
        if self.depolarizing_probability:
            features = features * (1.0 - self.depolarizing_probability)
        if self.shots is not None:
            if self.training:
                raise RuntimeError("Finite-shot sampling is evaluation-only")
            probability_plus = ((features + 1.0) / 2.0).clamp(0.0, 1.0)
            counts = torch.distributions.Binomial(
                total_count=float(self.shots), probs=probability_plus
            ).sample()
            features = 2.0 * counts / float(self.shots) - 1.0
        return features

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        return self.output_projection(self.expectation_features(condition))


class ClassicalConditioner(nn.Module):
    """Parameter-matched deterministic control with identical input/output sizes."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 550) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        return self.network(condition)
