from __future__ import annotations

import argparse
import platform

import numpy as np
import torch

from _bootstrap import bootstrap

bootstrap()

from qrem.config import load_config, output_dir, project_path, sha256_file, write_json
from qrem.data import QREMDataset
from qrem.preprocessing import fit_preprocessing


def main(config_path: str) -> None:
    config = load_config(config_path)
    dataset = QREMDataset(config, "train")
    state = fit_preprocessing(
        dataset,
        float(config["data"]["semantic_sign"]),
        float(config["data"]["d0_m"]),
    )
    destination = output_dir(config)
    state.save(destination / "preprocessing.json")
    manifest = project_path(config, config["data"]["manifest"])
    write_json(
        destination / "environment.json",
        {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "numpy": np.__version__,
            "manifest_sha256": sha256_file(manifest),
            "provenance": config["experiment"]["provenance"],
        },
    )
    print(
        f"Prepared {len(dataset)} training REMs; pixels={state.training_pixels}, "
        f"prior_a={state.prior_a:.4f}, prior_n={state.prior_n:.4f}, "
        f"signal_std={state.signal_std:.4f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/smoke.yaml")
    main(parser.parse_args().config)
