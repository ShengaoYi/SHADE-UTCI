"""Manifest reading and file layout of the patch dataset (see README, "Data layout")."""

from __future__ import annotations

import csv
from pathlib import Path


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_manifest(path: Path, split: str | None = None) -> list[dict]:
    rows = _read_csv(path)
    parsed = []
    for row in rows:
        if split is not None and row["split"] != split:
            continue
        for field in ("hour", "target_band"):
            row[field] = int(row[field])
        if row.get("representative_hour") in (None, ""):
            row["representative_hour"] = float(row["hour"]) + 0.5
        for field in (
            "representative_hour", "center_longitude", "center_latitude",
            "mean_elevation_m", "utc_offset_hours", "solar_altitude_deg",
            "solar_azimuth_deg",
        ):
            row[field] = float(row[field])
        parsed.append(row)
    return parsed


def required_paths(config, row: dict) -> dict[str, Path]:
    center_root = config.DATA_ROOT / row["city"]
    halo_root = config.HALO_DATA_ROOT / row["city"]
    sample_id, date = row["sample_id"], row["date"]
    result = {
        f"morph:{name}": halo_root / name / f"tile_{sample_id}.tif"
        for name in config.MORPHOLOGY_VARIABLES
    }
    result["mask"] = halo_root / "InputValidMask" / f"tile_{sample_id}.tif"
    result.update({
        f"met:{name}": center_root / "Met" / name / date / f"{name}_{sample_id}.tif"
        for name in config.MET_VARIABLES
    })
    result.update({
        f"target:{name}": center_root / "Outputs" / date / name / f"tile_{sample_id}.tif"
        for name in config.TARGET_VARIABLES
    })
    return result
