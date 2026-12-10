"""End-to-end smoke test on a tiny synthetic dataset (CPU, a few minutes).

    python tests/smoke_test.py

Writes GeoTIFFs in the layout described in the README (small 160-pixel contexts and
96-pixel patches instead of 896 / 512), then runs one epoch of train.py, evaluate.py,
predict.py and scripts/precompute_shadow_cache.py against it, and checks that a
full-size SHADE-UTCI has 20,587,942 parameters. Numbers are meaningless; the test only
checks that the pipeline runs and that cached and computed shadow agree exactly.
Everything is written to a temporary directory.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rasterio
from rasterio.transform import from_origin

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import config  # noqa: E402

CONTEXT, PATCH = 160, 96
CITY, DATE = "Testville", "2020-07-21"
SPLITS = {"train": ["0_0", "0_96"], "val": ["96_0"], "test": ["96_96"]}
MET = {"Wind": (2.0, 1.0), "RH": (40.0, 10.0), "Td": (30.0, 4.0), "press": (95.0, 1.0),
       "Kdn": (400.0, 300.0), "Kdiff": (100.0, 50.0), "Kdir": (500.0, 300.0), "Wd": (180.0, 90.0)}
CRS = "EPSG:32612"


def write(path, arrays, transform, nodata=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = np.asarray(arrays, np.float32)
    if arrays.ndim == 2:
        arrays = arrays[None]
    with rasterio.open(path, "w", driver="GTiff", width=arrays.shape[-1], height=arrays.shape[-2],
                       count=arrays.shape[0], dtype="float32", crs=CRS, transform=transform,
                       nodata=nodata) as out:
        out.write(arrays)


def sun(hour):
    altitude = 70.0 * math.sin(math.pi * (hour + 0.5 - 6.0) / 14.0)
    return altitude, 90.0 + 180.0 * (hour + 0.5 - 6.0) / 14.0


def make_dataset(root: Path):
    rng = np.random.default_rng(0)
    rows = []
    margin = (CONTEXT - PATCH) // 2
    for split, ids in SPLITS.items():
        for sample_id in ids:
            x0, y0 = 400000.0 + 200 * len(rows), 3700000.0
            context_transform = from_origin(x0, y0, 1.0, 1.0)
            centre_transform = from_origin(x0 + margin, y0 - margin, 1.0, 1.0)
            building = np.zeros((CONTEXT, CONTEXT), np.float32)
            for _ in range(12):
                r, c = rng.integers(0, CONTEXT - 20, 2)
                building[r:r + rng.integers(6, 20), c:c + rng.integers(6, 20)] = rng.uniform(4, 30)
            trees = np.where((rng.random((CONTEXT, CONTEXT)) > 0.9) & (building == 0),
                             rng.uniform(3, 12, (CONTEXT, CONTEXT)), 0).astype(np.float32)
            dem = (300 + 0.02 * np.arange(CONTEXT)[None, :] + np.zeros((CONTEXT, 1))).astype(np.float32)
            halo = root / "context896" / CITY
            for name, values in (("BuildingHeight", building), ("Trees", trees), ("DEM", dem),
                                 ("InputValidMask", np.ones_like(dem))):
                write(halo / name / f"tile_{sample_id}.tif", values, context_transform)
            centre = root / "patches512" / CITY
            for name, (mean, std) in MET.items():
                bands = mean + std * rng.standard_normal((24, 1, 1)) + np.zeros((24, PATCH, PATCH))
                write(centre / "Met" / name / DATE / f"{name}_{sample_id}.tif", bands, centre_transform)
            ground = building[margin:margin + PATCH, margin:margin + PATCH] < 2
            for name in config.TARGET_VARIABLES:
                bands = rng.normal(30 if name in ("UTCI", "TMRT", "Tg") else 200, 5, (24, PATCH, PATCH))
                if name == "Shadow":
                    bands = (rng.random((24, PATCH, PATCH)) > 0.4).astype(np.float32)
                bands = np.where(ground[None], bands, -9999)
                write(centre / "Outputs" / DATE / name / f"tile_{sample_id}.tif", bands, centre_transform,
                      nodata=-9999)
            for hour in range(24):
                altitude, azimuth = sun(hour)
                rows.append(dict(split=split, city=CITY, date=DATE, sample_id=sample_id,
                                 source_tile=sample_id.split("_")[0], hour=hour, target_band=hour + 1,
                                 representative_hour=hour + 0.5, center_longitude=-111.9,
                                 center_latitude=33.4, mean_elevation_m=330.0, utc_offset_hours=-7.0,
                                 solar_altitude_deg=altitude, solar_azimuth_deg=azimuth))
    manifest = root / "manifest.csv"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    stats = dict(training_manifest_hash=digest,
                 inputs={"BuildingHeight": dict(mean=3.0, std=6.0), "Trees": dict(mean=1.0, std=3.0),
                         "DEM": dict(mean=330.0, std=10.0),
                         **{k: dict(mean=m, std=s) for k, (m, s) in MET.items()}},
                 targets={n: dict(mean=0.5 if n == "Shadow" else (30.0 if n in ("UTCI", "TMRT", "Tg") else 200.0),
                                  std=0.5 if n == "Shadow" else 5.0) for n in config.TARGET_VARIABLES})
    (root / "normalization_stats.json").write_text(json.dumps(stats, indent=2))


def main():
    root = Path(tempfile.mkdtemp(prefix="shade_utci_smoke_"))
    print(f"[SMOKE] {root}")
    make_dataset(root / "data")
    overrides = dict(
        DATA_ROOT=root / "data" / "patches512", HALO_DATA_ROOT=root / "data" / "context896",
        ACTIVE_MANIFEST_PATH=root / "data" / "manifest.csv", STATS_PATH=root / "data" / "normalization_stats.json",
        EXPERIMENT_ROOT=root / "runs", CHECKPOINT_DIR=root / "runs" / "checkpoints",
        LOG_CSV=root / "runs" / "training_log.csv", HOURLY_LOG_CSV=root / "runs" / "hourly_metrics.csv",
        EPOCH_METRICS_DIR=root / "runs" / "epoch_metrics", PREDICTION_OUTPUT_DIR=root / "runs" / "predictions",
        CONTEXT_SIZE=CONTEXT, PATCH_SIZE=PATCH, CONTEXT_MARGIN=(CONTEXT - PATCH) // 2,
        EPOCHS=1, NUM_WORKERS=0, BATCH_SIZE=4, GRADIENT_ACCUMULATION_STEPS=2, AMP=False,
        MID_EPOCH_CHECKPOINT_BATCHES=0, CUDA_VISIBLE_DEVICES="",
    )
    for name, value in overrides.items():
        setattr(config, name, value)

    from shade_utci.factory import build_model
    stats = json.loads(config.STATS_PATH.read_text())["targets"]
    full = SimpleNamespace(**{k: v for k, v in vars(config).items() if not k.startswith("__")})
    full.CONTEXT_SIZE, full.PATCH_SIZE = 896, 512
    count = sum(p.numel() for p in build_model(full, SimpleNamespace(input_channels=13, scalar_channels=12),
                                               stats).parameters())
    assert count == 20_587_942, count
    print(f"[OK] full-size SHADE-UTCI parameters: {count:,}")

    import train
    train.main()
    assert (config.CHECKPOINT_DIR / "best.pt").is_file()
    print("[OK] train.py")

    import evaluate
    evaluate.main()
    report = json.loads((config.EXPERIMENT_ROOT / "strict_metrics_test_latest_full.json").read_text())
    assert report["rows"] == 24 and "UTCI" in report["metrics"]["global_pixel"]
    print("[OK] evaluate.py")

    import predict
    predict.main()
    with rasterio.open(config.PREDICTION_OUTPUT_DIR / CITY / DATE / "UTCI_96_96.tif") as tif:
        values = tif.read()
        assert tif.count == 24 and values.shape[1:] == (PATCH, PATCH)
        assert np.isfinite(values).any() and np.isnan(values).any()   # buildings are NoData
    print("[OK] predict.py")

    sys.path.insert(0, str(REPO / "scripts"))
    import precompute_shadow_cache as cache
    cache.CACHE_ROOT, cache.GEOMETRY_WORKERS, cache.VERIFY_ROWS = root / "shadow_cache", 0, 8
    cache.main()
    print("[OK] scripts/precompute_shadow_cache.py (cached == computed)")
    print(f"[PASS] smoke test; files in {root}")


if __name__ == "__main__":
    main()
