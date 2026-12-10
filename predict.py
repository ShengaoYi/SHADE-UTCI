"""Predict hourly UTCI and Tmrt for patches of the manifest and write them as GeoTIFFs.

    python predict.py

Only the inputs are read (morphology context and meteorology); SOLWEIG outputs are not
needed. For every selected (city, date, sample_id) one GeoTIFF per variable is written to
config.PREDICTION_OUTPUT_DIR / <city> / <date> / <variable>_<sample_id>.tif, with one band
per manifest hour (band description HH:30). Pixels outside the valid domain and buildings
taller than BUILDING_MASK_M are NoData, as in the SOLWEIG outputs.
"""

from __future__ import annotations

import os

import config

# =============================================================================
# EDIT HERE
# =============================================================================
GPU_ID = config.CUDA_VISIBLE_DEVICES
# None = config.CHECKPOINT_DIR / "best.pt"; released weights: config.REPO_ROOT / "weights" / "shade_utci.pt"
CHECKPOINT_PATH = None
SPLIT = "test"                # manifest split to read rows from
# Patches to predict as (city, date, sample_id); None = every patch of SPLIT.
PATCHES = None                # e.g. [("Phoenix", "2020-06-22", "3000_6000_0_512")]
VARIABLES = ("UTCI", "TMRT")  # any of config.TARGET_VARIABLES
BATCH_SIZE = 8
BUILDING_MASK_M = 2.0         # SOLWEIG writes no pedestrian output on buildings at least this tall
# =============================================================================

os.environ["CUDA_VISIBLE_DEVICES"] = GPU_ID

import numpy as np
import rasterio
import torch
from rasterio.transform import Affine
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from shade_utci.dataset import SolweigPatchDataset
from shade_utci.factory import build_model
from shade_utci.index import required_paths
from shade_utci.stats import load_stats


UNITS = {"UTCI": "degC", "TMRT": "degC", "Tg": "degC", "Kdown": "W m-2", "Kup": "W m-2",
         "Ldown": "W m-2", "Lup": "W m-2", "Sstr": "W m-2", "Shadow": "1"}


def main():
    dataset = SolweigPatchDataset(config, SPLIT)
    dataset.read_targets = False
    groups = {}
    for index, row in enumerate(dataset.rows):
        key = (row["city"], row["date"], row["sample_id"])
        if PATCHES is None or key in set(map(tuple, PATCHES)):
            groups.setdefault(key, []).append(index)
    if not groups:
        raise RuntimeError(f"No manifest rows of split {SPLIT!r} match PATCHES")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stats = load_stats(config.STATS_PATH)["targets"]
    model = build_model(config, dataset, stats).to(device).eval()
    checkpoint_path = CHECKPOINT_PATH or config.CHECKPOINT_DIR / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if checkpoint.get("model_type") != model.MODEL_TYPE:
        raise ValueError(f"Checkpoint model type {checkpoint.get('model_type')!r} != {model.MODEL_TYPE!r}")
    model.load_state_dict(checkpoint["model"])
    channels = [config.TARGET_VARIABLES.index(v) for v in VARIABLES]
    base = dataset.input_channels
    margin, size = config.CONTEXT_MARGIN, config.PATCH_SIZE

    for (city, date, sample_id), indices in tqdm(sorted(groups.items()), desc="Predict", dynamic_ncols=True):
        indices = sorted(indices, key=lambda i: dataset.rows[i]["hour"])
        hours, fields, nodata = [], [], None
        loader = DataLoader(Subset(dataset, indices), batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=min(config.NUM_WORKERS, 4))
        with torch.inference_mode():
            for batch in loader:
                with torch.amp.autocast(device_type=device.type, enabled=config.AMP and device.type == "cuda"):
                    prediction, _ = model(batch["inputs"].to(device), batch["scalars"].to(device),
                                          batch["physics_forcing"].to(device))
                prediction = prediction.float().cpu().numpy()
                for k, c in enumerate(channels):
                    name = config.TARGET_VARIABLES[c]
                    prediction[:, c] = prediction[:, c] * stats[name]["std"] + stats[name]["mean"]
                fields.append(prediction[:, channels])
                hours += batch["hour"].tolist()
                if nodata is None:
                    raw = batch["inputs"][0, base:base + 4, margin:margin + size, margin:margin + size].numpy()
                    nodata = (raw[3] < 0.5) | (raw[0] >= BUILDING_MASK_M)
        fields = np.concatenate(fields)                       # hour, variable, y, x
        fields[:, :, nodata] = np.nan
        reference = rasterio.open(required_paths(config, dataset.rows[indices[0]])["mask"])
        transform = reference.transform * Affine.translation(margin, margin)
        folder = config.PREDICTION_OUTPUT_DIR / city / date
        folder.mkdir(parents=True, exist_ok=True)
        for k, name in enumerate(VARIABLES):
            path = folder / f"{name}_{sample_id}.tif"
            profile = dict(driver="GTiff", width=size, height=size, count=len(hours), dtype="float32",
                           crs=reference.crs, transform=transform, nodata=np.nan, compress="deflate")
            with rasterio.open(path, "w", **profile) as out:
                for band, hour in enumerate(hours, start=1):
                    out.write(fields[band - 1, k].astype(np.float32), band)
                    out.set_band_description(band, f"{hour:02d}:30")
                out.update_tags(variable=name, units=UNITS.get(name, ""), model=model.MODEL_TYPE,
                                checkpoint_epoch=str(checkpoint.get("epoch", "")))
        reference.close()
    print(f"[DONE] {len(groups)} patches -> {config.PREDICTION_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
