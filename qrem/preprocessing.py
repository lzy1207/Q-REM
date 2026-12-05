from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import read_json, write_json


@dataclass(frozen=True)
class PreprocessingState:
    signal_mean: float
    signal_std: float
    prior_a: float
    prior_n: float
    d0_m: float
    semantic_sign: float
    training_pixels: int

    def save(self, path: str | Path) -> None:
        write_json(path, asdict(self))

    @classmethod
    def load(cls, path: str | Path) -> "PreprocessingState":
        return cls(**read_json(path))


def fit_preprocessing(dataset: Any, semantic_sign: float, d0_m: float) -> PreprocessingState:
    """Fit signal statistics and the log-distance prior by streaming train pixels."""
    count = 0
    total = 0.0
    total_sq = 0.0
    xtx = np.zeros((2, 2), dtype=np.float64)
    xty = np.zeros(2, dtype=np.float64)

    for sample in dataset:
        rem = sample["rem"].squeeze(0).numpy().astype(np.float64)
        scene = sample["scene"].numpy()
        valid = sample["valid_mask"].squeeze(0).numpy() > 0.5
        outdoor = valid & (scene[0] < 0.5)
        y = semantic_sign * rem
        height, width = rem.shape
        yy, xx = np.mgrid[:height, :width]
        tx_x, tx_y = sample["tx_xy"].numpy()
        scale = float(sample["meters_per_pixel"])
        distance = np.sqrt((xx - tx_x) ** 2 + (yy - tx_y) ** 2) * scale
        phi = -10.0 * np.log10((distance + d0_m) / d0_m)
        x = np.stack([np.ones_like(phi[outdoor]), phi[outdoor]], axis=1)
        values = y[outdoor]
        xtx += x.T @ x
        xty += x.T @ values
        count += int(values.size)
        total += float(values.sum())
        total_sq += float(np.square(values).sum())

    if count < 2:
        raise ValueError("Not enough receiver-valid training pixels")
    beta = np.linalg.pinv(xtx) @ xty
    mean = total / count
    variance = max(total_sq / count - mean * mean, 1e-12)
    return PreprocessingState(
        signal_mean=float(mean),
        signal_std=float(np.sqrt(variance)),
        prior_a=float(beta[0]),
        prior_n=float(max(beta[1], 0.1)),
        d0_m=float(d0_m),
        semantic_sign=float(semantic_sign),
        training_pixels=count,
    )


def log_distance_prior(
    tx_xy: torch.Tensor,
    height: int,
    width: int,
    meters_per_pixel: torch.Tensor,
    state: PreprocessingState,
) -> torch.Tensor:
    device, dtype = tx_xy.device, tx_xy.dtype
    yy, xx = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype),
        indexing="ij",
    )
    dx = xx.unsqueeze(0) - tx_xy[:, 0, None, None]
    dy = yy.unsqueeze(0) - tx_xy[:, 1, None, None]
    scale = meters_per_pixel.reshape(-1, 1, 1).to(device=device, dtype=dtype)
    distance = torch.sqrt(dx.square() + dy.square() + 1e-12) * scale
    prior = state.prior_a - 10.0 * state.prior_n * torch.log10(
        (distance + state.d0_m) / state.d0_m
    )
    return prior.unsqueeze(1)


def prepare_batch(
    batch: dict[str, Any], state: PreprocessingState
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rem = batch["rem"]
    height, width = rem.shape[-2:]
    y = state.semantic_sign * rem
    prior = log_distance_prior(
        batch["tx_xy"], height, width, batch["meters_per_pixel"], state
    )
    residual = (y - prior) / state.signal_std
    outdoor_mask = batch["valid_mask"] * (batch["scene"][:, 0:1] < 0.5).to(rem.dtype)
    return y, prior, residual, outdoor_mask
