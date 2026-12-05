from __future__ import annotations

import torch
import torch.nn.functional as functional


def masked_mean(value: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return (value * mask).sum() / (mask.sum() + eps)


def masked_l1(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return masked_mean((prediction - target).abs(), mask)


def masked_gradient_l1(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    pred_x = prediction[..., :, 1:] - prediction[..., :, :-1]
    true_x = target[..., :, 1:] - target[..., :, :-1]
    mask_x = mask[..., :, 1:] * mask[..., :, :-1]
    pred_y = prediction[..., 1:, :] - prediction[..., :-1, :]
    true_y = target[..., 1:, :] - target[..., :-1, :]
    mask_y = mask[..., 1:, :] * mask[..., :-1, :]
    return 0.5 * (masked_l1(pred_x, true_x, mask_x) + masked_l1(pred_y, true_y, mask_y))


def masked_ssim(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, window: int = 3
) -> torch.Tensor:
    padding = window // 2
    mu_x = functional.avg_pool2d(prediction, window, stride=1, padding=padding)
    mu_y = functional.avg_pool2d(target, window, stride=1, padding=padding)
    var_x = functional.avg_pool2d(prediction.square(), window, 1, padding) - mu_x.square()
    var_y = functional.avg_pool2d(target.square(), window, 1, padding) - mu_y.square()
    covariance = functional.avg_pool2d(prediction * target, window, 1, padding) - mu_x * mu_y
    dynamic = torch.maximum(target.amax(dim=(-2, -1), keepdim=True) - target.amin(
        dim=(-2, -1), keepdim=True
    ), target.new_tensor(1.0))
    c1 = (0.01 * dynamic).square()
    c2 = (0.03 * dynamic).square()
    score = ((2 * mu_x * mu_y + c1) * (2 * covariance + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (var_x + var_y + c2) + 1e-8
    )
    return masked_mean(score, mask).clamp(-1.0, 1.0)


def autoencoder_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weights: dict[str, float],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    rec = masked_l1(prediction, target, mask)
    grad = masked_gradient_l1(prediction, target, mask)
    ssim = 1.0 - masked_ssim(prediction, target, mask)
    total = weights["reconstruction"] * rec + weights["gradient"] * grad + weights["ssim"] * ssim
    return total, {"reconstruction": rec, "gradient": grad, "ssim": ssim}
