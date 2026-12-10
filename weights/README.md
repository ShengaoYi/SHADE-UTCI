# Trained weights (placeholder)

The trained SHADE-UTCI weights used in the paper are not yet released. They will be placed here (or linked from here) together with their normalization statistics.

## Expected files

| File | Contents |
|---|---|
| `shade_utci.pt` | PyTorch checkpoint of the eight-city benchmark model, selected epoch 61 |
| `normalization_stats.json` | Input and target normalization statistics of the benchmark training split (the checkpoint only loads with these) |
| `SHA256SUMS` | Checksums of the two files |

The checkpoint is a dictionary with these keys:

- `model`: the state dict;
- `model_type`: `DecoupledExactShadow-v7b:9b62693e0db6`;
- `target_variables`;
- `training_manifest_hash`;
- `epoch`.

The `model_type` string is the architecture identifier that `shade_utci/factory.py` builds from `config.py`. A checkpoint loads only when the two match, so do not change the architecture settings in `config.py`.

## Use

1. Put both files in this folder and set `STATS_PATH = REPO_ROOT / "weights" / "normalization_stats.json"` in `config.py`.
2. In `evaluate.py` or `predict.py`, set `CHECKPOINT_PATH = config.REPO_ROOT / "weights" / "shade_utci.pt"`.
3. The inputs must follow the data layout in the main README: 1-m rasters in a projected metric CRS, an 896 × 896 context around each 512 × 512 patch, and ERA5-Land-derived hourly forcing at HH:30 local standard time.

Download link and DOI: to be added.
