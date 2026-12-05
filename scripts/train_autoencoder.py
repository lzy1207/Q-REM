from __future__ import annotations

import argparse

import torch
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
    load_preprocessing,
    move_to_device,
    save_checkpoint,
    set_seed,
    write_history,
)
from qrem.losses import autoencoder_loss
from qrem.preprocessing import prepare_batch


def main(config_path: str) -> None:
    config = load_config(config_path)
    set_seed(int(config["experiment"]["seed"]))
    device = get_device(config)
    state = load_preprocessing(config)
    dataset = QREMDataset(config, "train")
    stage = config["training"]["autoencoder"]
    loader = DataLoader(
        dataset,
        batch_size=int(stage["batch_size"]),
        shuffle=True,
        num_workers=int(config["training"]["num_workers"]),
        pin_memory=device.type == "cuda",
    )
    autoencoder, _, _, _ = build_models(config)
    autoencoder.to(device).train()
    optimizer = torch.optim.AdamW(
        autoencoder.parameters(),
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
        progress = tqdm(loader, desc=f"AE epoch {epoch + 1}")
        for batch in progress:
            batch = move_to_device(batch, device)
            _, _, residual, mask = prepare_batch(batch, state)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                prediction = autoencoder(residual)
                loss, parts = autoencoder_loss(
                    prediction, residual, mask, config["loss"]["autoencoder"]
                )
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                autoencoder.parameters(), float(config["training"]["gradient_clip"])
            )
            scaler.step(optimizer)
            scaler.update()
            global_step += 1
            record = {"step": global_step, "loss": float(loss.item())}
            record.update({key: float(value.item()) for key, value in parts.items()})
            history.append(record)
            progress.set_postfix(loss=f"{loss.item():.4f}")
            if max_steps is not None and global_step >= int(max_steps):
                stop = True
                break
        if stop:
            break
    save_checkpoint(
        output_dir(config) / "autoencoder.pt",
        {
            "autoencoder": autoencoder.state_dict(),
            "metadata": checkpoint_metadata(config, "autoencoder"),
        },
    )
    write_history(config, "autoencoder", history)
    print(f"Saved autoencoder checkpoint after {global_step} steps on {device}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/smoke.yaml")
    main(parser.parse_args().config)
