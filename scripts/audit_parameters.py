from __future__ import annotations

import argparse

from _bootstrap import bootstrap

bootstrap()

from qrem.config import load_config
from qrem.engine import build_models, parameter_count


def main(config_path: str) -> None:
    config = load_config(config_path)
    autoencoder, condition_encoder, unet, _ = build_models(config)
    conditioner = condition_encoder.conditioner
    print(f"Autoencoder trainable parameters: {parameter_count(autoencoder):,}")
    print(f"Condition encoder total:         {parameter_count(condition_encoder):,}")
    print(f"Conditioner branch only:         {parameter_count(conditioner):,}")
    print(f"Latent U-Net:                    {parameter_count(unet):,}")
    print(f"All instantiated modules:        {parameter_count(autoencoder) + parameter_count(condition_encoder) + parameter_count(unet):,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/paper.yaml")
    main(parser.parse_args().config)
