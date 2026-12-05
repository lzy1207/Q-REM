from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from _bootstrap import bootstrap

bootstrap()

from qrem.config import load_config, output_dir, project_path
from qrem.data import QREMDataset
from qrem.engine import get_device, load_preprocessing, move_to_device, set_seed
from qrem.inference import load_inference_models, predict_batch


def colorize(values: np.ndarray, minimum: float, maximum: float) -> np.ndarray:
    normalized = np.clip((values - minimum) / max(maximum - minimum, 1e-8), 0.0, 1.0)
    anchors = np.array(
        [[20, 30, 90], [30, 120, 180], [70, 190, 120], [245, 210, 60], [180, 30, 30]],
        dtype=np.float32,
    )
    position = normalized * (len(anchors) - 1)
    lower = np.floor(position).astype(int)
    upper = np.minimum(lower + 1, len(anchors) - 1)
    fraction = (position - lower)[..., None]
    return ((1 - fraction) * anchors[lower] + fraction * anchors[upper]).astype(np.uint8)


def make_preview(target: np.ndarray, prediction: np.ndarray, tx_xy: np.ndarray) -> Image.Image:
    common_min = float(min(target.min(), prediction.min()))
    common_max = float(max(target.max(), prediction.max()))
    error = np.abs(prediction - target)
    panels = [
        ("Target", colorize(target, common_min, common_max)),
        ("Q-REM", colorize(prediction, common_min, common_max)),
        ("Absolute error", colorize(error, 0.0, float(max(error.max(), 1e-6)))),
    ]
    scale = max(1, 256 // target.shape[0])
    width = target.shape[1] * scale
    height = target.shape[0] * scale
    canvas = Image.new("RGB", (len(panels) * width, height + 24), "white")
    draw = ImageDraw.Draw(canvas)
    resampling = getattr(Image, "Resampling", Image).NEAREST
    for index, (title, array) in enumerate(panels):
        panel = Image.fromarray(array).resize((width, height), resampling)
        canvas.paste(panel, (index * width, 24))
        draw.text((index * width + 5, 5), title, fill="black")
        x = int(round(float(tx_xy[0]) * scale)) + index * width
        y = int(round(float(tx_xy[1]) * scale)) + 24
        draw.line((x - 5, y, x + 5, y), fill="red", width=2)
        draw.line((x, y - 5, x, y + 5), fill="red", width=2)
    return canvas


def main(config_path: str, checkpoint: str) -> None:
    config = load_config(config_path)
    set_seed(int(config["experiment"]["seed"]))
    device = get_device(config)
    preprocessing = load_preprocessing(config)
    dataset = QREMDataset(config, str(config["evaluation"]["split"]))
    batch = next(iter(DataLoader(dataset, batch_size=1, shuffle=False)))
    batch = move_to_device(batch, device)
    checkpoint_path = project_path(config, checkpoint)
    models = load_inference_models(config, checkpoint_path, device)
    prediction = predict_batch(
        config,
        batch,
        preprocessing,
        *models,
        device,
        int(config["experiment"]["seed"]),
    )
    target = batch["rem"]
    destination = output_dir(config) / "samples"
    destination.mkdir(parents=True, exist_ok=True)
    prediction_np = prediction[0, 0].detach().cpu().numpy()
    target_np = target[0, 0].detach().cpu().numpy()
    tx_np = batch["tx_xy"][0].detach().cpu().numpy()
    np.savez_compressed(
        destination / "prediction.npz",
        prediction=prediction_np,
        target=target_np,
        valid_mask=batch["valid_mask"][0, 0].detach().cpu().numpy(),
        tx_xy=tx_np,
        provenance=config["experiment"]["provenance"],
    )
    make_preview(target_np, prediction_np, tx_np).save(destination / "prediction.png")
    print(f"Saved prediction arrays and preview to {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/smoke.yaml")
    parser.add_argument("--checkpoint", default="outputs/paper/qrem.pt")
    arguments = parser.parse_args()
    main(arguments.config, arguments.checkpoint)
