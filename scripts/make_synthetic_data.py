from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np

from _bootstrap import bootstrap

bootstrap()

from qrem.config import load_config, project_path


def smooth_noise(rng: np.random.Generator, height: int, width: int) -> np.ndarray:
    noise = rng.normal(size=(height, width)).astype(np.float32)
    for _ in range(3):
        noise = (
            noise
            + np.roll(noise, 1, 0)
            + np.roll(noise, -1, 0)
            + np.roll(noise, 1, 1)
            + np.roll(noise, -1, 1)
        ) / 5.0
    return noise


def make_scene(rng: np.random.Generator, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    occupancy = np.zeros((height, width), dtype=np.float32)
    building_height = np.zeros_like(occupancy)
    for _ in range(5):
        x0 = int(rng.integers(2, max(3, width - 8)))
        y0 = int(rng.integers(2, max(3, height - 8)))
        w = int(rng.integers(3, min(8, width - x0)))
        h = int(rng.integers(3, min(8, height - y0)))
        occupancy[y0 : y0 + h, x0 : x0 + w] = 1.0
        building_height[y0 : y0 + h, x0 : x0 + w] = rng.uniform(0.3, 1.0)
    valid = np.ones_like(occupancy)
    return np.stack([occupancy, building_height, valid]), occupancy


def choose_tx(rng: np.random.Generator, occupancy: np.ndarray) -> np.ndarray:
    height, width = occupancy.shape
    for _ in range(100):
        tx = np.array([rng.integers(2, width - 2), rng.integers(2, height - 2)], dtype=np.float32)
        if occupancy[int(tx[1]), int(tx[0])] < 0.5:
            return tx
    raise RuntimeError("Could not choose an outdoor transmitter")


def generate(config_path: str, overwrite: bool) -> None:
    config = load_config(config_path)
    root = project_path(config, config["data"]["root"])
    if root.exists() and overwrite:
        shutil.rmtree(root)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} already exists; pass --overwrite")
    samples_dir = root / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    height, width = map(int, config["data"]["resolution"])
    rng = np.random.default_rng(int(config["experiment"]["seed"]))
    rows = []
    for scene_index in range(6):
        scene, occupancy = make_scene(rng, height, width)
        split = "train" if scene_index < 4 else ("val" if scene_index == 4 else "test")
        city_id = f"city_{scene_index // 2}"
        scene_id = f"scene_{scene_index:03d}"
        texture = 1.5 * smooth_noise(rng, height, width)
        yy, xx = np.mgrid[:height, :width]
        shadow = sum(np.roll(occupancy, shift, axis=1) for shift in range(1, 5)) / 4.0
        for tx_index in range(2):
            tx = choose_tx(rng, occupancy)
            distance = np.sqrt((xx - tx[0]) ** 2 + (yy - tx[1]) ** 2)
            prior = -28.0 - 21.0 * np.log10(distance + 1.0)
            directional = 1.2 * np.sin(0.2 * (xx - tx[0])) * np.cos(0.2 * (yy - tx[1]))
            rem = prior - 4.0 * shadow - 2.0 * scene[1] + texture + directional
            tx_id = f"tx_{tx_index:02d}"
            filename = f"{scene_id}_{tx_id}.npz"
            np.savez_compressed(
                samples_dir / filename,
                rem=rem.astype(np.float32),
                scene=scene.astype(np.float32),
                valid_mask=scene[2].astype(np.float32),
                los_mask=(1.0 - occupancy).astype(np.float32),
                tx_xy=tx,
                meters_per_pixel=np.float32(1.0),
            )
            rows.append(
                {
                    "dataset": config["data"]["dataset"],
                    "protocol": config["data"]["protocol"],
                    "city_id": city_id,
                    "scene_id": scene_id,
                    "tx_id": tx_id,
                    "tx_x": f"{tx[0]:.3f}",
                    "tx_y": f"{tx[1]:.3f}",
                    "split": split,
                    "path": f"samples/{filename}",
                }
            )
    manifest = root / "split_manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} synthetic smoke samples and {manifest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/smoke.yaml")
    parser.add_argument("--overwrite", action="store_true")
    arguments = parser.parse_args()
    generate(arguments.config, arguments.overwrite)
