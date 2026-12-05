from __future__ import annotations

import argparse
import csv
import math

import numpy as np
from torch.utils.data import DataLoader

from _bootstrap import bootstrap

bootstrap()

from qrem.config import load_config, output_dir, project_path, sha256_file, write_json
from qrem.data import QREMDataset
from qrem.engine import get_device, load_preprocessing, move_to_device, set_seed
from qrem.inference import load_inference_models, predict_batch
from qrem.metrics import image_metrics


def main(config_path: str, checkpoint: str) -> None:
    config = load_config(config_path)
    seed = int(config["experiment"]["seed"])
    set_seed(seed)
    device = get_device(config)
    preprocessing = load_preprocessing(config)
    split = str(config["evaluation"]["split"])
    dataset = QREMDataset(config, split)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    models = load_inference_models(config, project_path(config, checkpoint), device)
    limit = config["evaluation"].get("limit")
    rows = []
    for index, batch in enumerate(loader):
        if limit is not None and index >= int(limit):
            break
        batch = move_to_device(batch, device)
        prediction = predict_batch(
            config, batch, preprocessing, *models, device, seed + index
        )
        outdoor = batch["valid_mask"] * (batch["scene"][:, 0:1] < 0.5).to(
            batch["valid_mask"].dtype
        )
        metrics = image_metrics(
            prediction,
            batch["rem"],
            outdoor,
            batch["tx_xy"],
            int(config["loss"]["physics"]["radial_bins"]),
        )
        row = {
            "sample_id": batch["sample_id"][0],
            "dataset": batch["dataset"][0],
            "protocol": batch["protocol"][0],
            "city_id": batch["city_id"][0],
            "scene_id": batch["scene_id"][0],
            "tx_id": batch["tx_id"][0],
            "seed": seed + index,
            **metrics,
        }
        rows.append(row)
        print(f"[{index + 1}/{min(len(dataset), int(limit) if limit else len(dataset))}] "
              f"{row['sample_id']} RMSE={row['rmse']:.4f}")
    if not rows:
        raise RuntimeError("Evaluation produced no rows")
    destination = output_dir(config) / "evaluation"
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "per_sample_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metric_names = ["rmse", "mae", "ssim", "radial_mae", "trend_violation"]
    summary = {}
    for name in metric_names:
        values = np.asarray([row[name] for row in rows], dtype=np.float64)
        summary[name] = {
            "mean": float(np.nanmean(values)),
            "std": float(np.nanstd(values)),
            "count": int(np.isfinite(values).sum()),
        }
    manifest = project_path(config, config["data"]["manifest"])
    write_json(
        destination / "summary.json",
        {
            "provenance": config["experiment"]["provenance"],
            "dataset": config["data"]["dataset"],
            "protocol": config["data"]["protocol"],
            "split": split,
            "manifest_sha256": sha256_file(manifest),
            "checkpoint": str(project_path(config, checkpoint)),
            "metrics": summary,
        },
    )
    print(f"Saved {len(rows)} per-sample rows and summary to {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/smoke.yaml")
    parser.add_argument("--checkpoint", default="outputs/paper/qrem.pt")
    arguments = parser.parse_args()
    main(arguments.config, arguments.checkpoint)
