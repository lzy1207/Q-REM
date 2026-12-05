from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import output_dir, project_path, sha256_file, write_json
from .diffusion import DiffusionSchedule
from .models import ConditionEncoder, LatentUNet, ResidualAutoencoder
from .preprocessing import PreprocessingState


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(config: dict[str, Any]) -> torch.device:
    requested = str(config["runtime"].get("device", "auto"))
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def move_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}
    return value


def build_models(
    config: dict[str, Any]
) -> tuple[ResidualAutoencoder, ConditionEncoder, LatentUNet, DiffusionSchedule]:
    model = config["model"]
    ae_config = model["autoencoder"]
    autoencoder = ResidualAutoencoder(
        list(ae_config["channels"]), int(ae_config["latent_channels"])
    )
    condition_encoder = ConditionEncoder(config)
    unet_config = model["unet"]
    scene_config = model["scene_encoder"]
    condition_config = model["conditioning"]
    height = int(config["data"]["resolution"][0])
    latent_resolution = height // int(ae_config["compression"])
    coordinate_dim = 2 + 4 * int(condition_config["fourier_bands"])
    unet = LatentUNet(
        latent_channels=int(ae_config["latent_channels"]),
        spatial_channels=int(scene_config["spatial_dim"]) + 1,
        base_channels=int(unet_config["base_channels"]),
        channel_mult=list(unet_config["channel_mult"]),
        num_res_blocks=int(unet_config["num_res_blocks"]),
        attention_resolutions=list(unet_config["attention_resolutions"]),
        latent_resolution=latent_resolution,
        time_dim=int(unet_config["time_dim"]),
        coordinate_dim=coordinate_dim,
        global_condition_dim=int(condition_config["film_dim"]),
    )
    diffusion = DiffusionSchedule(
        int(config["diffusion"]["train_steps"]), float(config["diffusion"]["cosine_s"])
    )
    return autoencoder, condition_encoder, unet, diffusion


def parameter_count(module: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def checkpoint_metadata(config: dict[str, Any], stage: str) -> dict[str, Any]:
    manifest = project_path(config, config["data"]["manifest"])
    return {
        "stage": stage,
        "seed": int(config["experiment"]["seed"]),
        "manifest_sha256": sha256_file(manifest),
        "config_path": os.path.relpath(config["_config_path"], config["_project_root"]),
        "provenance": config["experiment"]["provenance"],
        "torch_version": str(torch.__version__),
        "cuda_version": None if torch.version.cuda is None else str(torch.version.cuda),
    }


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, destination)


def load_checkpoint(path: str | Path, device: torch.device) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def preprocessing_path(config: dict[str, Any]) -> Path:
    return output_dir(config) / "preprocessing.json"


def load_preprocessing(config: dict[str, Any]) -> PreprocessingState:
    path = preprocessing_path(config)
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; run scripts/prepare_data.py first")
    return PreprocessingState.load(path)


def write_history(config: dict[str, Any], name: str, history: list[dict[str, float]]) -> None:
    write_json(output_dir(config) / f"{name}_history.json", history)
