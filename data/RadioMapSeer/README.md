# RadioMapSeer

Q-REM uses radio maps from the IEEE DataPort collection cited in the paper. Refer to the dataset providers for access, documentation, and citation details.

- [IEEE DataPort collection](https://ieee-dataport.org/documents/dataset-pathloss-and-toa-radio-maps-localization-application)
- [RadioMapSeer project page](https://radiomapseer.github.io/index.html)

## Prepare Q-REM inputs

1. Associate each radio map with its urban scene, transmitter coordinates, building geometry, and receiver-validity mask.
2. Export each map and its scene rasters as one `.npz` sample under `data/real/RadioMapSeer/samples/`. Use the [shared input format](../README.md) and set `data.semantic_sign` for the exported map convention.
3. Create `data/real/RadioMapSeer/split_manifest.csv` using the [manifest example](../split_manifest.example.csv). Set `dataset` to `RadioMapSeer` and keep sample paths relative to `data.root`.

## Configure a run

Copy [the training configuration](../../configs/paper.yaml) and update these keys. The example uses the unseen-city protocol with seed 0.

```yaml
experiment:
  output_dir: outputs/radiomapseer/unseen_city/seed_0
data:
  dataset: RadioMapSeer
  protocol: unseen_city
  root: data/real/RadioMapSeer
  manifest: data/real/RadioMapSeer/split_manifest.csv
```

Match the protocol to your manifest and pass your configuration to the [training and evaluation commands](../../README.md#training-and-evaluation).
