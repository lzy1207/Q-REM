# Data input format

Download data from the [original dataset providers](../README.md#datasets). Put processed samples under `data/real/` and create `data/real/split_manifest.csv`, or set alternative paths in [the training configuration](../configs/paper.yaml).

Store each sample in an `.npz` file with the following fields.

| Field | Shape | Meaning |
| --- | --- | --- |
| `rem` | `[H, W]` | Radio map in dB or dBm, according to the dataset convention |
| `scene` | `[3, H, W]` | Building occupancy, normalized building height, and receiver-validity mask |
| `valid_mask` | `[H, W]` | Receiver-validity mask |
| `los_mask` | `[H, W]`, optional | Line-of-sight or free-space mask for propagation constraints |
| `tx_xy` | `[2]`, optional | Transmitter coordinates in pixel units, ordered as x and y. Defaults to the manifest coordinates. |
| `meters_per_pixel` | Scalar, optional | Distance in meters per pixel. Defaults to 1. |

Set `data.semantic_sign` to `1` when higher map values indicate stronger reception, or to `-1` when higher values indicate greater path loss.

The [example manifest](split_manifest.example.csv) shows the required CSV columns. The `path` column is relative to `data.root`. Match the `dataset` and `protocol` values to the configuration. Use consistent scene identifiers and include at least two training transmitter locations in each scene used for physics-aware fine-tuning. Under the unseen-city protocol, keep all samples from each city in the same split.
