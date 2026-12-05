from __future__ import annotations

import argparse

import torch
import torch.nn.functional as functional
from torch.utils.data import DataLoader
from tqdm import tqdm

from _bootstrap import bootstrap

bootstrap()

from qrem.config import load_config, output_dir
from qrem.data import PairedQREMDataset, QREMDataset
from qrem.diffusion import alpha_at
from qrem.engine import (
    build_models,
    checkpoint_metadata,
    get_device,
    load_checkpoint,
    load_preprocessing,
    move_to_device,
    save_checkpoint,
    set_seed,
    write_history,
)
from qrem.physics import (
    coordinate_pair_loss,
    dilate_mask,
    radial_propagation_loss,
    snr_physics_weight,
    tx_local_loss,
)
from qrem.preprocessing import prepare_batch


def main(config_path: str) -> None:
    config = load_config(config_path)
    set_seed(int(config["experiment"]["seed"]))
    device = get_device(config)
    state = load_preprocessing(config)
    base_dataset = QREMDataset(config, "train")
    dataset = PairedQREMDataset(base_dataset)
    stage = config["training"]["physics"]
    loader = DataLoader(
        dataset,
        batch_size=int(stage["batch_size"]),
        shuffle=True,
        num_workers=int(config["training"]["num_workers"]),
        pin_memory=device.type == "cuda",
    )
    autoencoder, condition_encoder, unet, diffusion = build_models(config)
    checkpoint = load_checkpoint(output_dir(config) / "diffusion.pt", device)
    autoencoder.load_state_dict(checkpoint["autoencoder"])
    condition_encoder.load_state_dict(checkpoint["condition_encoder"])
    unet.load_state_dict(checkpoint["unet"])
    autoencoder.to(device).eval().requires_grad_(False)
    condition_encoder.to(device).train()
    unet.to(device).train()
    diffusion.to(device)
    parameters = list(condition_encoder.parameters()) + list(unet.parameters())
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(stage["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    amp_enabled = bool(config["runtime"].get("mixed_precision", False)) and device.type == "cuda"
    scaler = (
        torch.amp.GradScaler("cuda", enabled=amp_enabled)
        if hasattr(torch.amp, "GradScaler")
        else torch.cuda.amp.GradScaler(enabled=amp_enabled)
    )
    physics = config["loss"]["physics"]
    max_steps = stage.get("max_steps")
    planned_steps = int(stage["epochs"]) * len(loader)
    if max_steps is not None:
        planned_steps = min(planned_steps, int(max_steps))
    warmup_steps = max(1, int(planned_steps * float(physics["warmup_fraction"])))
    global_step = 0
    history = []
    stop = False
    for epoch in range(int(stage["epochs"])):
        progress = tqdm(loader, desc=f"Physics epoch {epoch + 1}")
        for paired_batch in progress:
            primary = move_to_device(paired_batch["primary"], device)
            pair = move_to_device(paired_batch["pair"], device)
            y, prior, residual, outdoor = prepare_batch(primary, state)
            paired_y, paired_prior, paired_residual, paired_outdoor = prepare_batch(pair, state)
            with torch.no_grad():
                clean = autoencoder.encode(residual)
                paired_clean = autoencoder.encode(paired_residual)
            time = torch.randint(0, diffusion.steps, (clean.shape[0],), device=device)
            shared_noise = torch.randn_like(clean)
            noisy = diffusion.q_sample(clean, time, shared_noise)
            paired_noisy = diffusion.q_sample(paired_clean, time, shared_noise)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                spatial, coordinate, global_condition = condition_encoder(
                    primary["scene"], primary["tx_xy"]
                )
                pair_spatial, pair_coordinate, pair_global = condition_encoder(
                    pair["scene"], pair["tx_xy"]
                )
                predicted_noise = unet(noisy, time, spatial, coordinate, global_condition)
                paired_predicted_noise = unet(
                    paired_noisy, time, pair_spatial, pair_coordinate, pair_global
                )
                diffusion_loss = 0.5 * (
                    functional.mse_loss(predicted_noise, shared_noise)
                    + functional.mse_loss(paired_predicted_noise, shared_noise)
                )
                predicted_clean = diffusion.predict_clean(noisy, time, predicted_noise)
                paired_predicted_clean = diffusion.predict_clean(
                    paired_noisy, time, paired_predicted_noise
                )
                predicted_y = prior + autoencoder.decode(predicted_clean) * state.signal_std
                paired_predicted_y = (
                    paired_prior + autoencoder.decode(paired_predicted_clean) * state.signal_std
                )
                tx_loss = tx_local_loss(
                    predicted_y,
                    y,
                    outdoor,
                    primary["tx_xy"],
                    float(physics["tx_radius_px"]),
                )
                radius = int(physics["boundary_dilation_px"])
                primary_boundary = dilate_mask(primary["scene"][:, 0:1], radius)
                paired_boundary = dilate_mask(pair["scene"][:, 0:1], radius)
                primary_physics_mask = primary["valid_mask"] * (primary_boundary < 0.5)
                paired_physics_mask = pair["valid_mask"] * (paired_boundary < 0.5)
                free_mask = primary_physics_mask * primary["los_mask"]
                radial_loss = radial_propagation_loss(
                    predicted_y,
                    free_mask,
                    primary["tx_xy"],
                    int(physics["radial_bins"]),
                    int(physics["min_radial_pixels"]),
                    float(physics["radial_margin_db"]),
                )
                pair_loss = coordinate_pair_loss(
                    predicted_y,
                    paired_predicted_y,
                    y,
                    paired_y,
                    primary_physics_mask * paired_physics_mask,
                    primary["tx_xy"],
                    pair["tx_xy"],
                    float(physics["pair_sigma_normalized"]),
                )
                auxiliary = (
                    float(physics["tx"]) * tx_loss
                    + float(physics["radial"]) * radial_loss
                    + float(physics["pair"]) * pair_loss
                )
                snr_weight = snr_physics_weight(alpha_at(diffusion, time)).mean()
                warmup = min(1.0, (global_step + 1) / warmup_steps)
                loss = diffusion_loss + warmup * snr_weight * auxiliary
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                parameters, float(config["training"]["gradient_clip"])
            )
            scaler.step(optimizer)
            scaler.update()
            global_step += 1
            history.append(
                {
                    "step": global_step,
                    "loss": float(loss.item()),
                    "diffusion": float(diffusion_loss.item()),
                    "tx": float(tx_loss.item()),
                    "radial": float(radial_loss.item()),
                    "pair": float(pair_loss.item()),
                    "snr_weight": float(snr_weight.item()),
                    "warmup": warmup,
                }
            )
            progress.set_postfix(loss=f"{loss.item():.4f}")
            if max_steps is not None and global_step >= int(max_steps):
                stop = True
                break
        if stop:
            break
    save_checkpoint(
        output_dir(config) / "qrem.pt",
        {
            "autoencoder": autoencoder.state_dict(),
            "condition_encoder": condition_encoder.state_dict(),
            "unet": unet.state_dict(),
            "metadata": checkpoint_metadata(config, "physics_finetune"),
        },
    )
    write_history(config, "physics", history)
    print(f"Saved Q-REM checkpoint after {global_step} physics-aware steps on {device}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/smoke.yaml")
    main(parser.parse_args().config)
