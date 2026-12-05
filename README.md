# Q-REM

**Hybrid Quantum-Conditioned Physics-Aware Latent Diffusion for Continuous Radio Map Generation**

Accepted at AAAI 2027 (AAAI-27)

Q-REM generates radio environment maps conditioned on a continuous transmitter coordinate and scene geometry. A compact parameterized quantum circuit provides global conditioning for a classical latent diffusion model. Q-REM combines an analytical log-distance propagation prior with a learned residual map.

## Release status

The initial release includes the core PyTorch implementation, a synthetic-data walkthrough, and unit tests. The walkthrough exercises preprocessing, training, sampling, and evaluation on generated maps. Its outputs are labeled `synthetic_smoke`.

After the paper is published, we plan to add the proceedings link and verified experiment materials, including documentation for exact data splits, real-data preprocessing, and evaluation. We plan to share checkpoints and supporting artifacts as verification and redistribution permissions allow.

## Datasets

The paper evaluates on RadioMapSeer and UrbanRadio3D using unseen-transmitter-coordinate, spatial-block extrapolation, and unseen-city protocols. See the original providers for dataset access and usage terms.

- [RadioMapSeer dataset and related IEEE DataPort collections](https://radiomapseer.github.io/index.html)
- [UrbanRadio3D dataset](https://github.com/UNIC-Lab/UrbanRadio3D)

The quick start generates its own sample maps and requires no dataset downloads.

## Project structure

| Path | Contents |
| --- | --- |
| `qrem/` | Data loading, propagation prior, autoencoder, latent diffusion, quantum conditioning, and physics-aware losses |
| `configs/smoke.yaml` | Small synthetic-run configuration |
| `scripts/` | Synthetic data generation, preprocessing, training, sampling, and evaluation entry points |
| `tests/` | Unit tests for diffusion, models, physics, and quantum conditioning |

## Environment

Use Python 3.10 or later with PyTorch 2.1 or later. The example was tested on macOS with Python 3.12 and PyTorch 2.15 on CPU.

```bash
git clone https://github.com/lzy1207/Q-REM.git
cd Q-REM
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Quick start

From the repository root:

```bash
bash run_smoke.sh
```

The smoke test generates samples under `data/smoke/` and write checkpoints, predictions, and metrics under `outputs/smoke/`. The evaluation summary is at `outputs/smoke/evaluation/summary.json`.

To run the unit tests independently:

```bash
python -m unittest discover -s tests -v
```

## Citation

The proceedings link will be added after publication.

```bibtex
@inproceedings{liu2027qrem,
  title     = {{Q-REM}: Hybrid Quantum-Conditioned Physics-Aware Latent Diffusion for Continuous Radio Map Generation},
  author    = {Liu, Zhaoyu and Gu, Fei and Yang, Yuan and Li, Peide and Wang, Xiangkai and Wei, YuLin and Cao, Liu},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  note      = {Accepted}
}
```

## License

The code is provided under the [MIT License](LICENSE).
