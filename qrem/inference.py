from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .config import project_path, sha256_file
from .engine import build_models, load_checkpoint
from .preprocessing import PreprocessingState, prepare_batch


def load_inference_models(
    config: dict[str, Any], checkpoint_path: str | Path, device: torch.device
):
    autoencoder, condition_encoder, unet, diffusion = build_models(config)
    checkpoint = load_checkpoint(checkpoint_path, device)
    manifest = project_path(config, config["data"]["manifest"])
    expected_hash = checkpoint.get("metadata", {}).get("manifest_sha256")
    if expected_hash and expected_hash != sha256_file(manifest):
        raise RuntimeError("Split manifest changed after checkpoint creation")
    autoencoder.load_state_dict(checkpoint["autoencoder"])
    condition_encoder.load_state_dict(checkpoint["condition_encoder"])
    unet.load_state_dict(checkpoint["unet"])
    autoencoder.to(device).eval()
    condition_encoder.to(device).eval()
    unet.to(device).eval()
    diffusion.to(device)
    return autoencoder, condition_encoder, unet, diffusion


@torch.no_grad()
def predict_batch(
    config: dict[str, Any],
    batch: dict[str, Any],
    preprocessing: PreprocessingState,
    autoencoder,
    condition_encoder,
    unet,
    diffusion,
    device: torch.device,
    seed: int,
) -> torch.Tensor:
    _, prior, _, _ = prepare_batch(batch, preprocessing)
    spatial, coordinate, global_condition = condition_encoder(batch["scene"], batch["tx_xy"])
    compression = int(config["model"]["autoencoder"]["compression"])
    latent_channels = int(config["model"]["autoencoder"]["latent_channels"])
    height, width = batch["rem"].shape[-2:]
    shape = (batch["rem"].shape[0], latent_channels, height // compression, width // compression)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    def model_fn(latent: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        return unet(latent, time, spatial, coordinate, global_condition)

    latent = diffusion.ddim_sample(
        model_fn,
        shape,
        int(config["diffusion"]["sample_steps"]),
        device,
        generator,
    )
    residual = autoencoder.decode(latent) * preprocessing.signal_std
    unified_prediction = prior + residual
    return preprocessing.semantic_sign * unified_prediction
