from __future__ import annotations

import argparse

import torch
import torch.nn.functional as functional
from torch.utils.data import DataLoader
from tqdm import tqdm

from _bootstrap import bootstrap

bootstrap()

from qrem.config import load_config, output_dir
from qrem.data import QREMDataset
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
from qrem.preprocessing import prepare_batch


def main(config_path: str) -> None:
    config = load_config(config_path)
    set_seed(int(config["experiment"]["seed"]))
    device = get_device(config)
    state = load_preprocessing(config)
    dataset = QREMDataset(config, "train")
    stage = config["training"]["diffusion"]
    loader = DataLoader(
        dataset,
        batch_size=int(stage["batch_size"]),
        shuffle=True,
        num_workers=int(config["training"]["num_workers"]),
        pin_memory=device.type == "cuda",
    )
    autoencoder, condition_encoder, unet, diffusion = build_models(config)
    checkpoint = load_checkpoint(output_dir(config) / "autoencoder.pt", device)
    autoencoder.load_state_dict(checkpoint["autoencoder"])
    autoencoder.to(device).eval()
    autoencoder.requires_grad_(False)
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
    max_steps = stage.get("max_steps")
    global_step = 0
    history = []
    stop = False
    for epoch in range(int(stage["epochs"])):
        progress = tqdm(loader, desc=f"LDM epoch {epoch + 1}")
        for batch in progress:
            batch = move_to_device(batch, device)
            _, _, residual, _ = prepare_batch(batch, state)
            with torch.no_grad():
                clean = autoencoder.encode(residual)
            time = torch.randint(0, diffusion.steps, (clean.shape[0],), device=device)
            noise = torch.randn_like(clean)
            noisy = diffusion.q_sample(clean, time, noise)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                spatial, coordinate, global_condition = condition_encoder(
                    batch["scene"], batch["tx_xy"]
                )
                prediction = unet(noisy, time, spatial, coordinate, global_condition)
                loss = functional.mse_loss(prediction, noise)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                parameters, float(config["training"]["gradient_clip"])
            )
            scaler.step(optimizer)
            scaler.update()
            global_step += 1
            history.append({"step": global_step, "diffusion_loss": float(loss.item())})
            progress.set_postfix(loss=f"{loss.item():.4f}")
            if max_steps is not None and global_step >= int(max_steps):
                stop = True
                break
        if stop:
            break
    save_checkpoint(
        output_dir(config) / "diffusion.pt",
        {
            "autoencoder": autoencoder.state_dict(),
            "condition_encoder": condition_encoder.state_dict(),
            "unet": unet.state_dict(),
            "metadata": checkpoint_metadata(config, "diffusion"),
        },
    )
    write_history(config, "diffusion", history)
    print(f"Saved diffusion checkpoint after {global_step} steps on {device}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/smoke.yaml")
    main(parser.parse_args().config)
