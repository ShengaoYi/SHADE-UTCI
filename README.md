# SHADE-UTCI

Code for the **Shadow-Hybrid Attention-Decoupled Emulator for the Universal Thermal Climate Index (SHADE-UTCI)**, from the paper *A physics-hybrid emulator brings street-scale heat stress modeling to urban design*.

SHADE-UTCI emulates SOLWEIG at 1-m resolution. It computes ground shading with the SOLWEIG shadow algorithm and learns the remaining radiative exchange and surface-temperature processes:

- A static encoder reads building height, canopy height, terrain and a validity mask on an 896 × 896-pixel context. It runs once per location.
- An hourly branch combines four exact shadow maps (hours *h* to *h*−3), meteorological forcing and solar geometry. It does this through FiLM and height-aware solar attention (HSA).
- The network predicts mean radiant temperature (T<sub>mrt</sub>) and seven auxiliary radiation and surface fields for the central 512 × 512 pixels.
- UTCI is computed from the predicted T<sub>mrt</sub> with the fixed UTCI polynomial.

The model has 20,587,942 parameters.

## Contents

| Path | Purpose |
|---|---|
| `shade_utci/` | Model, exact shadow (port of the SOLWEIG-GPU shadow function), UTCI polynomial, dataset reader, losses and evaluation metrics |
| `config.py` | Data locations and every model, loss and training setting used in the paper |
| `train.py` | Training from random initialization, restartable (end-of-epoch and mid-epoch checkpoints) |
| `evaluate.py` | Pooled, city, hourly, source-tile and patch-level metrics in physical units on a manifest split |
| `predict.py` | Hourly UTCI / T<sub>mrt</sub> GeoTIFFs for selected patches (inputs only; no SOLWEIG outputs needed) |
| `scripts/precompute_shadow_cache.py` | Optional lossless cache of the exact shadow; training is much faster and results are bit-identical |
| `tests/smoke_test.py` | End-to-end test on a small synthetic dataset (CPU) |
| `weights/` | Placeholder for the trained weights (not yet released) |

Not included:

- the SOLWEIG-GPU simulations;
- the construction of the multi-city dataset and benchmark subset;
- the comparison models;
- the Shadeprint web application.

## Installation

Python ≥ 3.10 and PyTorch ≥ 2.3 are required. A CUDA GPU is required for training; inference also runs on the CPU.

```bash
pip install -r requirements.txt
python tests/smoke_test.py
```

## Data layout

All rasters are GeoTIFFs on the same north-up, square-pixel grid in a projected, metre-based CRS. `DATA_ROOT`, `HALO_DATA_ROOT`, the manifest and the statistics file are set in `config.py`.

```
HALO_DATA_ROOT/<city>/BuildingHeight/tile_<sample_id>.tif     896 x 896, building height above ground (m)
HALO_DATA_ROOT/<city>/Trees/tile_<sample_id>.tif              896 x 896, canopy height above ground (m)
HALO_DATA_ROOT/<city>/DEM/tile_<sample_id>.tif                896 x 896, terrain elevation (m)
HALO_DATA_ROOT/<city>/InputValidMask/tile_<sample_id>.tif     896 x 896, 1 = valid
DATA_ROOT/<city>/Met/<name>/<date>/<name>_<sample_id>.tif     512 x 512, 24 bands (band k = hour k-1)
DATA_ROOT/<city>/Outputs/<date>/<target>/tile_<sample_id>.tif 512 x 512 SOLWEIG outputs (training and evaluation only)
```

The 512 × 512 patch is the centre of its 896 × 896 context, which leaves a 192-pixel margin on each side.

**Meteorological rasters** (`<name>`), hourly means at HH:30 local standard time:

| Name | Variable |
|---|---|
| `Wind` | 10-m wind speed (m s⁻¹) |
| `RH` | relative humidity (%) |
| `Td` | 2-m air temperature (°C) |
| `press` | surface pressure (SOLWEIG forcing units) |
| `Kdn` | global horizontal irradiance (W m⁻²) |
| `Kdiff` | diffuse horizontal irradiance (W m⁻²) |
| `Kdir` | direct normal irradiance (W m⁻²) |
| `Wd` | wind direction (°) |

**SOLWEIG targets** (`<target>`): `UTCI`, `TMRT`, `Kdown`, `Kup`, `Ldown`, `Lup`, `Tg`, `Shadow` and `Sstr`. Band `target_band` of each file is the hour of the manifest row. Buildings taller than 2 m are NoData, as written by SOLWEIG.

**Manifest** (`ACTIVE_MANIFEST_PATH`) is a CSV with one row per patch-hour. Every patch-day must have all 24 hours, and all of them must be in the same split. Columns:

| Column | Meaning |
|---|---|
| `split` | `train`, `val` or `test` |
| `city`, `date` (YYYY-MM-DD), `sample_id` | patch identity, used in the file names above |
| `source_tile` | SOLWEIG simulation tile the patch was cut from (used for tile-level metrics and bootstrap) |
| `hour` | 0–23, interval starting at this hour in local standard time |
| `target_band` | band of the target rasters for this hour (normally `hour + 1`) |
| `representative_hour` | optional; default `hour + 0.5` |
| `solar_altitude_deg`, `solar_azimuth_deg` | sun position at the interval midpoint (SOLWEIG convention) |
| `center_longitude`, `center_latitude`, `mean_elevation_m`, `utc_offset_hours` | patch-level scalar features |

**Normalization statistics** (`STATS_PATH`) are a JSON file with:

- `inputs`: one `{mean, std}` per morphology and meteorological variable, except `Wd`, which is encoded as its sine and cosine;
- `targets`: one `{mean, std}` per target;
- `training_manifest_hash`: the hash of the manifest the statistics were computed from.

The statistics must be estimated from the training split only. A checkpoint stores the hash and only loads with the statistics it was trained with.

## Usage

All scripts take their settings from `config.py` and from the `EDIT HERE` block at the top of each script. No command-line flags are used.

```bash
python scripts/precompute_shadow_cache.py   # optional; then set V7_SHADOW_CACHE_ROOT in config.py
python train.py                             # checkpoints/best.pt = lowest thermal validation score
python evaluate.py                          # metrics JSON + hourly CSV in EXPERIMENT_ROOT
python predict.py                           # GeoTIFFs in EXPERIMENT_ROOT/predictions
```

The checkpoint is selected by a thermal validation score. For each of UTCI and T<sub>mrt</sub>, the score combines global RMSE (weight 0.50), patch-macro MAE (0.25) and source-tile-macro MAE (0.25), normalized by the training-set standard deviation of that variable. The two scores are then averaged. Training stops after 10 epochs without improvement or after 100 epochs. The test split is never used for model selection.

For many hours at one location, the static features can be reused:

```python
static = model.encode_static(spatial)                 # once per location
for hour in hours:
    prediction, outputs = model.decode_hour(static, spatial_h, scalars_h, forcing_h)
```

This gives the same result as `model(spatial, scalars, forcing)`.

## Trained weights

The weights of the paper (eight-city benchmark checkpoint, selected epoch 61) are **not yet released**. See [`weights/README.md`](weights/README.md) for the expected files and how to use them.

## License

GPL-3.0-or-later ([`LICENSE`](LICENSE)). This repository contains code derived from SOLWEIG-GPU (GPL-3.0); see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Citation

See [`CITATION.cff`](CITATION.cff). The paper reference will be added on publication.
