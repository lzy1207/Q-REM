from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import project_path


REQUIRED_MANIFEST_COLUMNS = {
    "dataset",
    "protocol",
    "city_id",
    "scene_id",
    "tx_id",
    "tx_x",
    "tx_y",
    "split",
    "path",
}


class QREMDataset(Dataset[dict[str, Any]]):
    """Manifest-driven dataset; sample identities are never inferred from paths."""

    def __init__(self, config: dict[str, Any], split: str) -> None:
        self.config = config
        self.data_config = config["data"]
        self.root = project_path(config, self.data_config["root"])
        self.manifest_path = project_path(config, self.data_config["manifest"])
        if not self.manifest_path.exists():
            raise FileNotFoundError(
                f"Missing split manifest: {self.manifest_path}. "
                "For a smoke run, execute scripts/make_synthetic_data.py first."
            )
        with self.manifest_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = set(reader.fieldnames or [])
            missing = REQUIRED_MANIFEST_COLUMNS - columns
            if missing:
                raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
            rows = list(reader)

        expected_dataset = self.data_config.get("dataset")
        expected_protocol = self.data_config.get("protocol")
        self.rows = [
            row
            for row in rows
            if row["split"] == split
            and (not expected_dataset or row["dataset"] == expected_dataset)
            and (not expected_protocol or row["protocol"] == expected_protocol)
        ]
        if not self.rows:
            raise ValueError(
                f"No rows for split={split!r}, dataset={expected_dataset!r}, "
                f"protocol={expected_protocol!r} in {self.manifest_path}"
            )

    def __len__(self) -> int:
        return len(self.rows)

    def _load_row(self, row: dict[str, str]) -> dict[str, Any]:
        path = (self.root / row["path"]).resolve()
        try:
            path.relative_to(self.root.resolve())
        except ValueError as exc:
            raise ValueError(f"Sample path escapes data root: {path}") from exc
        if not path.exists():
            raise FileNotFoundError(path)

        with np.load(path, allow_pickle=False) as archive:
            required = {"rem", "scene", "valid_mask"}
            missing = required - set(archive.files)
            if missing:
                raise ValueError(f"{path} is missing arrays: {sorted(missing)}")
            rem = np.asarray(archive["rem"], dtype=np.float32)
            scene = np.asarray(archive["scene"], dtype=np.float32)
            valid = np.asarray(archive["valid_mask"], dtype=np.float32)
            los = np.asarray(
                archive["los_mask"] if "los_mask" in archive.files else valid,
                dtype=np.float32,
            )
            tx = np.asarray(
                archive["tx_xy"]
                if "tx_xy" in archive.files
                else [float(row["tx_x"]), float(row["tx_y"])],
                dtype=np.float32,
            )
            meters_per_pixel = float(
                archive["meters_per_pixel"] if "meters_per_pixel" in archive.files else 1.0
            )

        if rem.ndim != 2 or valid.shape != rem.shape or los.shape != rem.shape:
            raise ValueError(f"REM/mask shapes are inconsistent in {path}")
        if scene.ndim != 3:
            raise ValueError(f"scene must have three dimensions in {path}")
        if scene.shape[0] != int(self.data_config["scene_channels"]):
            if scene.shape[-1] == int(self.data_config["scene_channels"]):
                scene = np.moveaxis(scene, -1, 0)
            else:
                raise ValueError(f"Unexpected scene shape {scene.shape} in {path}")
        if scene.shape[1:] != rem.shape:
            raise ValueError(f"Scene/REM shapes are inconsistent in {path}")

        return {
            "rem": torch.from_numpy(rem).unsqueeze(0),
            "scene": torch.from_numpy(scene),
            "valid_mask": torch.from_numpy(valid).unsqueeze(0),
            "los_mask": torch.from_numpy(los).unsqueeze(0),
            "tx_xy": torch.from_numpy(tx),
            "meters_per_pixel": torch.tensor(meters_per_pixel, dtype=torch.float32),
            "sample_id": f"{row['dataset']}:{row['protocol']}:{row['scene_id']}:{row['tx_id']}",
            "dataset": row["dataset"],
            "protocol": row["protocol"],
            "city_id": row["city_id"],
            "scene_id": row["scene_id"],
            "tx_id": row["tx_id"],
            "path": str(path),
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._load_row(self.rows[index])


class PairedQREMDataset(Dataset[dict[str, Any]]):
    """Pair each transmitter with the nearest different Tx in the same scene."""

    def __init__(self, dataset: QREMDataset) -> None:
        self.dataset = dataset
        groups: dict[str, list[int]] = defaultdict(list)
        for index, row in enumerate(dataset.rows):
            groups[row["scene_id"]].append(index)
        self.pairs: list[tuple[int, int]] = []
        for indices in groups.values():
            if len(indices) < 2:
                continue
            for index in indices:
                row = dataset.rows[index]
                xy = np.array([float(row["tx_x"]), float(row["tx_y"])])
                partner = min(
                    (other for other in indices if other != index),
                    key=lambda other: float(
                        np.linalg.norm(
                            xy
                            - np.array(
                                [
                                    float(dataset.rows[other]["tx_x"]),
                                    float(dataset.rows[other]["tx_y"]),
                                ]
                            )
                        )
                    ),
                )
                self.pairs.append((index, partner))
        if not self.pairs:
            raise ValueError("Physics fine-tuning needs at least two Tx samples per scene")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict[str, Any]:
        first, second = self.pairs[index]
        return {"primary": self.dataset[first], "pair": self.dataset[second]}
