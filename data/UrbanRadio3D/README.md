# UrbanRadio3D

UrbanRadio3D accompanies RadioDiff-3D and provides path-loss maps, building geometry and heights, and base-station coordinates. Follow the provider's access instructions and dataset documentation. [Official UrbanRadio3D repository](https://github.com/UNIC-Lab/UrbanRadio3D)

## Prepare Q-REM inputs

1. Associate each path-loss map with the corresponding building layout, building heights, and base-station position. Keep the map, raster geometry, and coordinates aligned on the same grid.
2. Export each two-dimensional map with its scene rasters as one `.npz` sample under `data/real/UrbanRadio3D/samples/`. See the [shared input format](../README.md) for units and receiver masks. Set `data.semantic_sign` to `-1` when higher exported values indicate greater path loss.
3. Create `data/real/UrbanRadio3D/split_manifest.csv` using the [manifest example](../split_manifest.example.csv). Set `dataset` to `UrbanRadio3D` and keep sample paths relative to `data.root`.

## Configure a run

Copy [the training configuration](../../configs/paper.yaml) and update these keys. The example uses the unseen-city protocol with seed 0.

```yaml
experiment:
  output_dir: outputs/urbanradio3d/unseen_city/seed_0
data:
  dataset: UrbanRadio3D
  protocol: unseen_city
  root: data/real/UrbanRadio3D
  manifest: data/real/UrbanRadio3D/split_manifest.csv
```

Match the protocol to your manifest and pass your configuration to the [training and evaluation commands](../../README.md#training-and-evaluation).
