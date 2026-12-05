from __future__ import annotations

import math

import torch
import torch.nn.functional as functional

from .losses import masked_l1


def dilate_mask(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return mask
    kernel = 2 * radius + 1
    return functional.max_pool2d(mask, kernel, stride=1, padding=radius)


def tx_local_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    tx_xy: torch.Tensor,
    radius_px: float,
) -> torch.Tensor:
    height, width = prediction.shape[-2:]
    yy, xx = torch.meshgrid(
        torch.arange(height, device=prediction.device, dtype=prediction.dtype),
        torch.arange(width, device=prediction.device, dtype=prediction.dtype),
        indexing="ij",
    )
    distance = torch.sqrt(
        (xx[None] - tx_xy[:, 0, None, None]).square()
        + (yy[None] - tx_xy[:, 1, None, None]).square()
    ).unsqueeze(1)
    local_mask = valid_mask * (distance <= radius_px).to(valid_mask.dtype)
    return masked_l1(prediction, target, local_mask)


def radial_propagation_loss(
    prediction: torch.Tensor,
    valid_free_mask: torch.Tensor,
    tx_xy: torch.Tensor,
    bins: int,
    min_pixels: int,
    margin_db: float,
) -> torch.Tensor:
    height, width = prediction.shape[-2:]
    yy, xx = torch.meshgrid(
        torch.arange(height, device=prediction.device, dtype=prediction.dtype),
        torch.arange(width, device=prediction.device, dtype=prediction.dtype),
        indexing="ij",
    )
    losses = []
    for batch_index in range(prediction.shape[0]):
        distance = torch.sqrt(
            (xx - tx_xy[batch_index, 0]).square() + (yy - tx_xy[batch_index, 1]).square()
        )
        maximum = torch.sqrt(
            prediction.new_tensor(float((height - 1) ** 2 + (width - 1) ** 2))
        )
        edges = torch.linspace(0.0, maximum, bins + 1, device=prediction.device)
        means: list[torch.Tensor | None] = []
        for index in range(bins):
            annulus = (distance >= edges[index]) & (distance < edges[index + 1])
            mask = annulus.to(prediction.dtype) * valid_free_mask[batch_index, 0]
            if int(mask.sum().detach().item()) < min_pixels:
                means.append(None)
            else:
                means.append((prediction[batch_index, 0] * mask).sum() / (mask.sum() + 1e-8))
        for near, far in zip(means[:-1], means[1:]):
            if near is not None and far is not None:
                losses.append(functional.relu(far - near + margin_db))
    if not losses:
        return prediction.sum() * 0.0
    return torch.stack(losses).mean()


def coordinate_pair_loss(
    prediction: torch.Tensor,
    paired_prediction: torch.Tensor,
    target: torch.Tensor,
    paired_target: torch.Tensor,
    shared_mask: torch.Tensor,
    tx_xy: torch.Tensor,
    paired_tx_xy: torch.Tensor,
    sigma_normalized: float,
) -> torch.Tensor:
    height, width = prediction.shape[-2:]
    scale = prediction.new_tensor([max(width - 1, 1), max(height - 1, 1)])
    delta = 2.0 * (tx_xy - paired_tx_xy) / scale
    weight = torch.exp(-delta.square().sum(dim=1) / (2.0 * sigma_normalized**2))
    error = ((prediction - paired_prediction) - (target - paired_target)).abs()
    per_sample = (error * shared_mask).sum(dim=(1, 2, 3)) / (
        shared_mask.sum(dim=(1, 2, 3)) + 1e-8
    )
    return (weight * per_sample).mean()


def snr_physics_weight(alpha_bar: torch.Tensor) -> torch.Tensor:
    snr = alpha_bar / (1.0 - alpha_bar).clamp_min(1e-8)
    return torch.sqrt(snr).clamp(max=1.0)


def radial_profile_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    tx_xy: torch.Tensor,
    bins: int = 16,
) -> tuple[float, float]:
    """Return radial MAE and adjacent-bin trend violation fraction."""
    height, width = prediction.shape[-2:]
    yy, xx = torch.meshgrid(
        torch.arange(height, device=prediction.device, dtype=prediction.dtype),
        torch.arange(width, device=prediction.device, dtype=prediction.dtype),
        indexing="ij",
    )
    distance = torch.sqrt((xx - tx_xy[0]) ** 2 + (yy - tx_xy[1]) ** 2)
    edges = torch.linspace(0.0, distance.max() + 1e-6, bins + 1, device=prediction.device)
    pred_means, target_means = [], []
    for index in range(bins):
        active = ((distance >= edges[index]) & (distance < edges[index + 1])).to(mask.dtype) * mask
        if active.sum() < 1:
            continue
        pred_means.append((prediction * active).sum() / active.sum())
        target_means.append((target * active).sum() / active.sum())
    if not pred_means:
        return float("nan"), float("nan")
    pred_values = torch.stack(pred_means)
    target_values = torch.stack(target_means)
    radial_mae = (pred_values - target_values).abs().mean().item()
    if len(pred_means) < 2:
        return radial_mae, float("nan")
    violations = (pred_values[1:] > pred_values[:-1]).float().mean().item()
    return radial_mae, violations
