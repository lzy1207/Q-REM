# Q-REM

**Hybrid Quantum-Conditioned Physics-Aware Latent Diffusion for Continuous Radio Map Generation**

Accepted at AAAI 2027 (AAAI-27)

Q-REM generates radio environment maps conditioned on a continuous transmitter coordinate and scene geometry. A compact parameterized quantum circuit provides global conditioning for a classical latent diffusion model. Q-REM combines an analytical log-distance propagation prior with a learned residual map.

## Datasets

The paper evaluates on RadioMapSeer and UrbanRadio3D using unseen-transmitter-coordinate, spatial-block extrapolation, and unseen-city protocols. The dataset guides cover access, input preparation, and configuration.

- [RadioMapSeer](data/RadioMapSeer/)
- [UrbanRadio3D](data/UrbanRadio3D/)

The training scripts accept processed `.npz` samples and a CSV split manifest. See the [input format](data/README.md#processed-sample-format) and [example manifest](data/split_manifest.example.csv). The study's frozen splits, dataset conversion scripts, and checkpoints are planned for a follow-up after publication.

## Project structure

| Path | Contents |
| --- | --- |
| `qrem/` | Data loading, propagation prior, autoencoder, latent diffusion, quantum conditioning, and physics-aware losses |
| `configs/paper.yaml` | Full-size 256 × 256 training configuration |
| `data/` | Dataset setup guides, input format, and example split manifest |
| `scripts/` | Preprocessing, three-stage training, sampling, evaluation, and quantum diagnostics |
| `tests/` | Unit tests for diffusion, models, physics, and quantum conditioning |

## Environment

Use Python 3.10 or later with PyTorch 2.1 or later.

```bash
git clone https://github.com/lzy1207/Q-REM.git
cd Q-REM
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Training and evaluation

Set `data.root`, `data.manifest`, `data.dataset`, and `data.protocol` in [the training configuration](configs/paper.yaml) to match your prepared data. The commands below use the default output directory, `outputs/paper/`. Use a separate output directory for each dataset, protocol, or seed and pass its checkpoint path to the evaluation scripts.

```bash
python scripts/prepare_data.py --config configs/paper.yaml
python scripts/train_autoencoder.py --config configs/paper.yaml
python scripts/train_diffusion.py --config configs/paper.yaml
python scripts/finetune_physics.py --config configs/paper.yaml
python scripts/sample.py --config configs/paper.yaml --checkpoint outputs/paper/qrem.pt
python scripts/evaluate.py --config configs/paper.yaml --checkpoint outputs/paper/qrem.pt
```

Preprocessing fits the normalization statistics and log-distance prior on the training split. Predictions are saved under `outputs/paper/samples/`. The evaluation writes per-sample metrics and a summary under `outputs/paper/evaluation/`.

For a trained quantum-conditioned model, run the simulator diagnostics to compare analytic expectations, finite-shot sampling, and the configured depolarizing noise model. The parameter audit reports counts for the configured architecture.

```bash
python scripts/evaluate_quantum_robustness.py --config configs/paper.yaml --checkpoint outputs/paper/qrem.pt
python scripts/audit_parameters.py --config configs/paper.yaml
```

## Unit tests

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
