from __future__ import annotations

import argparse
import csv

import numpy as np
import torch
from torch.utils.data import DataLoader

from _bootstrap import bootstrap

bootstrap()

from qrem.config import load_config, output_dir, project_path, write_json
from qrem.data import QREMDataset
from qrem.engine import get_device, load_preprocessing, move_to_device, set_seed
from qrem.inference import load_inference_models, predict_batch
from qrem.metrics import image_metrics
from qrem.models import normalized_fourier_features
from qrem.quantum import QuantumConditioner


@torch.no_grad()
def raw_features(condition_encoder, scene: torch.Tensor, tx_xy: torch.Tensor) -> torch.Tensor:
    _, descriptor = condition_encoder.scene_encoder(scene)
    coordinate = normalized_fourier_features(
        tx_xy, scene.shape[-2], scene.shape[-1], condition_encoder.fourier_bands
    )
    vector = torch.cat([coordinate, descriptor], dim=1)
    return condition_encoder.conditioner.expectation_features(vector)


def main(config_path: str, checkpoint: str) -> None:
    config = load_config(config_path)
    seed = int(config["experiment"]["seed"])
    set_seed(seed)
    device = get_device(config)
    preprocessing = load_preprocessing(config)
    dataset = QREMDataset(config, str(config["evaluation"]["split"]))
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    autoencoder, condition_encoder, unet, diffusion = load_inference_models(
        config, project_path(config, checkpoint), device
    )
    conditioner = condition_encoder.conditioner
    if not isinstance(conditioner, QuantumConditioner):
        raise TypeError("Quantum robustness evaluation requires conditioning.type=quantum")
    q_config = config["model"]["conditioning"]["quantum"]
    modes = [("analytic", None, 0.0)]
    modes.extend(
        (f"shots_{shots}", int(shots), 0.0)
        for shots in config["evaluation"]["quantum_shots"]
    )
    modes.extend(
        (f"depolarizing_{p}", None, float(p))
        for p in config["evaluation"]["depolarizing_probabilities"]
    )
    limit = config["evaluation"].get("limit")
    batches = []
    for index, batch in enumerate(loader):
        if limit is not None and index >= int(limit):
            break
        batches.append(move_to_device(batch, device))
    rows = []
    analytic_features = []
    for mode, shots, probability in modes:
        conditioner.shots = shots
        conditioner.depolarizing_probability = probability
        for index, batch in enumerate(batches):
            prediction = predict_batch(
                config,
                batch,
                preprocessing,
                autoencoder,
                condition_encoder,
                unet,
                diffusion,
                device,
                seed + index,
            )
            feature = raw_features(condition_encoder, batch["scene"], batch["tx_xy"])
            if mode == "analytic":
                analytic_features.append(feature.detach().clone())
                deviation = 0.0
            else:
                deviation = float((feature - analytic_features[index]).square().mean().sqrt().item())
            outdoor = batch["valid_mask"] * (batch["scene"][:, 0:1] < 0.5)
            metrics = image_metrics(
                prediction,
                batch["rem"],
                outdoor,
                batch["tx_xy"],
                int(config["loss"]["physics"]["radial_bins"]),
            )
            rows.append(
                {
                    "mode": mode,
                    "shots": "" if shots is None else shots,
                    "depolarizing_probability": probability,
                    "sample_id": batch["sample_id"][0],
                    "seed": seed + index,
                    "feature_deviation": deviation,
                    **metrics,
                }
            )
    conditioner.shots = q_config.get("shots")
    conditioner.depolarizing_probability = float(q_config.get("depolarizing_probability", 0.0))
    destination = output_dir(config) / "quantum_robustness"
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "per_sample.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for mode, _, _ in modes:
        selected = [row for row in rows if row["mode"] == mode]
        summary[mode] = {
            key: float(np.mean([float(row[key]) for row in selected]))
            for key in ("rmse", "feature_deviation")
        }
    write_json(
        destination / "summary.json",
        {"provenance": config["experiment"]["provenance"], "modes": summary},
    )
    print(f"Saved quantum robustness evaluation to {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/paper.yaml")
    parser.add_argument("--checkpoint", default="outputs/paper/qrem.pt")
    arguments = parser.parse_args()
    main(arguments.config, arguments.checkpoint)
