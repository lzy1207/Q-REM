from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import nn


def _extract(values: torch.Tensor, timesteps: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    selected = values.gather(0, timesteps)
    return selected.reshape(timesteps.shape[0], *([1] * (target.ndim - 1)))


class DiffusionSchedule(nn.Module):
    def __init__(self, steps: int = 1000, cosine_s: float = 0.008) -> None:
        super().__init__()
        grid = torch.linspace(0, steps, steps + 1, dtype=torch.float64)
        alpha_bar = torch.cos(((grid / steps) + cosine_s) / (1 + cosine_s) * math.pi / 2) ** 2
        alpha_bar = alpha_bar / alpha_bar[0]
        betas = (1.0 - alpha_bar[1:] / alpha_bar[:-1]).clamp(1e-5, 0.999)
        alphas = 1.0 - betas
        self.steps = steps
        self.register_buffer("betas", betas.float())
        self.register_buffer("alpha_bar", torch.cumprod(alphas, dim=0).float())

    def q_sample(
        self, clean: torch.Tensor, timesteps: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        alpha = _extract(self.alpha_bar, timesteps, clean)
        return alpha.sqrt() * clean + (1.0 - alpha).sqrt() * noise

    def predict_clean(
        self, noisy: torch.Tensor, timesteps: torch.Tensor, predicted_noise: torch.Tensor
    ) -> torch.Tensor:
        alpha = _extract(self.alpha_bar, timesteps, noisy)
        return (noisy - (1.0 - alpha).sqrt() * predicted_noise) / alpha.sqrt().clamp_min(1e-8)

    @torch.no_grad()
    def ddim_sample(
        self,
        model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        shape: tuple[int, ...],
        sample_steps: int,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        latent = torch.randn(shape, device=device, generator=generator)
        sequence = torch.linspace(self.steps - 1, 0, sample_steps, device=device).long()
        clean = latent
        for index, timestep in enumerate(sequence):
            time = torch.full((shape[0],), int(timestep.item()), device=device, dtype=torch.long)
            predicted_noise = model(latent, time)
            clean = self.predict_clean(latent, time, predicted_noise)
            if index == len(sequence) - 1:
                latent = clean
                break
            previous = sequence[index + 1]
            alpha_previous = self.alpha_bar[previous]
            latent = alpha_previous.sqrt() * clean + (1.0 - alpha_previous).sqrt() * predicted_noise
        return latent


def alpha_at(schedule: DiffusionSchedule, timesteps: torch.Tensor) -> torch.Tensor:
    return schedule.alpha_bar.gather(0, timesteps)
