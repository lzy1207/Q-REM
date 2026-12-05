from __future__ import annotations

import torch

from .losses import masked_ssim
from .physics import radial_profile_metrics


def image_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    tx_xy: torch.Tensor,
    radial_bins: int,
) -> dict[str, float]:
    denominator = mask.sum().clamp_min(1.0)
    difference = prediction - target
    rmse = torch.sqrt((difference.square() * mask).sum() / denominator)
    mae = (difference.abs() * mask).sum() / denominator
    ssim = masked_ssim(prediction, target, mask)
    radial_mae, violation = radial_profile_metrics(
        prediction[0, 0], target[0, 0], mask[0, 0], tx_xy[0], radial_bins
    )
    return {
        "rmse": float(rmse.item()),
        "mae": float(mae.item()),
        "ssim": float(ssim.item()),
        "radial_mae": radial_mae,
        "trend_violation": violation,
    }
