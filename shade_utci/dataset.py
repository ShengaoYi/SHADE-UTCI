"""Hourly 512 x 512 SOLWEIG training dataset."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .index import load_manifest, required_paths
from .raster import RasterCache, read_scaled
from .stats import load_stats
from .geometry_io import metric_basis, raw_geometry
from .shadow_cache import ShadowCacheReader


def scalar_features(row: dict) -> np.ndarray:
    from datetime import date as date_type
    parsed = date_type.fromisoformat(row["date"])
    doy = parsed.timetuple().tm_yday
    # ``hour`` remains the 0..23 interval/band index. ERA5-Land radiation is
    # an hourly mean, represented physically at the interval midpoint HH:30.
    hour_angle = 2.0 * math.pi * row["representative_hour"] / 24.0
    day_angle = 2.0 * math.pi * (doy - 1) / 365.25
    solar_alt = math.radians(row["solar_altitude_deg"])
    solar_az = math.radians(row["solar_azimuth_deg"])
    return np.asarray([
        math.sin(hour_angle), math.cos(hour_angle),
        math.sin(day_angle), math.cos(day_angle),
        math.sin(solar_alt), math.cos(solar_alt),
        math.sin(solar_az), math.cos(solar_az),
        row["center_latitude"] / 90.0,
        row["center_longitude"] / 180.0,
        np.clip(row["mean_elevation_m"] / 3000.0, -1.0, 3.0),
        row["utc_offset_hours"] / 12.0,
    ], dtype=np.float32)


class SolweigPatchDataset(Dataset):
    def __init__(self, config, split: str):
        self.config = config
        self.split = split
        all_rows = load_manifest(config.ACTIVE_MANIFEST_PATH, split=split)
        self.rows = all_rows
        # Sun position of earlier hours for the shadow history.
        # A patch-day keeps all 24 hours in one split.
        self.shadow_history_hours = getattr(config, "V7_SHADOW_HISTORY_HOURS", None)
        self._sun = {
            (row["city"], row["date"], row["sample_id"], row["hour"]):
                (float(row["solar_altitude_deg"]), float(row["solar_azimuth_deg"]))
            for row in all_rows
        }
        self.stats = load_stats(config.STATS_PATH)
        # Optional precomputed exact shadow (shadow_cache.py). None = the model computes it.
        cache_root = getattr(config, "V7_SHADOW_CACHE_ROOT", None)
        self.shadow_cache = (ShadowCacheReader(cache_root, config)
                             if cache_root is not None and self.shadow_history_hours is not None else None)
        self.cache: RasterCache | None = None
        if not self.rows:
            print(f"[WARNING] Dataset split {split!r} is empty")

    def __len__(self):
        return len(self.rows)

    @property
    def input_channels(self) -> int:
        # Wind direction is represented by sin/cos, adding one channel relative
        # to its single source raster and avoiding the false 359°/0° jump.
        met_channels = len(self.config.MET_VARIABLES) + int("Wd" in self.config.MET_VARIABLES)
        return len(self.config.MORPHOLOGY_VARIABLES) + met_channels + int(self.config.ADD_VALID_MASK_CHANNEL)

    @property
    def scalar_channels(self) -> int:
        return 12

    def _cache(self) -> RasterCache:
        if self.cache is None:
            self.cache = RasterCache()
        return self.cache

    def _center_crop(self, values: np.ndarray) -> np.ndarray:
        margin = int(self.config.CONTEXT_MARGIN)
        size = int(self.config.PATCH_SIZE)
        if values.shape != (
            int(self.config.CONTEXT_SIZE), int(self.config.CONTEXT_SIZE)
        ):
            raise ValueError(
                f"Expected halo array {self.config.CONTEXT_SIZE}x"
                f"{self.config.CONTEXT_SIZE}, got {values.shape}"
            )
        return values[margin:margin + size, margin:margin + size]

    def _pad_center_met(self, values: np.ndarray) -> np.ndarray:
        """Extend smooth center-512 ERA5 forcing over the morphology halo."""
        if values.shape != (int(self.config.PATCH_SIZE), int(self.config.PATCH_SIZE)):
            raise ValueError(
                f"Expected center met {self.config.PATCH_SIZE}x"
                f"{self.config.PATCH_SIZE}, got {values.shape}"
            )
        margin = int(self.config.CONTEXT_MARGIN)
        return np.pad(values, ((margin, margin), (margin, margin)), mode="edge")

    def _normalized_channel(self, path: Path, band: int, stats: dict, domain_mask: np.ndarray):
        dataset = self._cache().open(path)
        values, valid = read_scaled(dataset, band)
        return self._normalize_values(values, valid, stats, domain_mask)

    @staticmethod
    def _normalize_values(values, valid, stats: dict, domain_mask: np.ndarray):
        valid &= domain_mask
        normalized = np.zeros(values.shape, dtype=np.float32)
        normalized[valid] = (values[valid] - stats["mean"]) / stats["std"]
        normalized = np.clip(normalized, -10.0, 10.0)
        return normalized, valid

    def __getitem__(self, index: int):
        row = self.rows[index]
        paths = required_paths(self.config, row)
        mask_dataset = self._cache().open(paths["mask"])
        transform = mask_dataset.transform
        if (abs(transform.b) > 1e-8 or abs(transform.d) > 1e-8
                or transform.a <= 0 or transform.e >= 0
                or abs(transform.a + transform.e) > 1e-6):
            raise ValueError("Solar sampling requires north-up square raster pixels")
        mask_raw = mask_dataset.read(1, masked=True).filled(0)
        domain_mask = np.asarray(mask_raw == 1, dtype=bool)
        if domain_mask.shape != (
            int(self.config.CONTEXT_SIZE), int(self.config.CONTEXT_SIZE)
        ):
            raise ValueError(
                f"Halo mask has shape {domain_mask.shape}; expected "
                f"{self.config.CONTEXT_SIZE}x{self.config.CONTEXT_SIZE}"
            )
        center_domain = self._center_crop(domain_mask)

        inputs = []
        raw_values, raw_valid = {}, {}
        physical_forcing = {}
        tree_mask = np.zeros(domain_mask.shape, dtype=bool)
        for name in self.config.MORPHOLOGY_VARIABLES:
            source = self._cache().open(paths[f"morph:{name}"])
            if (source.crs != mask_dataset.crs or source.transform != mask_dataset.transform
                    or source.shape != mask_dataset.shape):
                raise ValueError(f"Raw geometry is not aligned: {source.name}")
            raw_values[name], raw_valid[name] = read_scaled(source, 1)
            if name == "Trees":
                dataset = self._cache().open(paths[f"morph:{name}"])
                values, valid = read_scaled(dataset, 1)
                tree_mask_full = valid & domain_mask & (
                    values > self.config.TREE_HEIGHT_THRESHOLD_M
                )
                tree_mask = self._center_crop(tree_mask_full)
                channel, _ = self._normalize_values(
                    values, valid, self.stats["inputs"][name], domain_mask
                )
            else:
                channel, _ = self._normalized_channel(
                    paths[f"morph:{name}"], 1, self.stats["inputs"][name], domain_mask
                )
            inputs.append(channel)
        for name in self.config.MET_VARIABLES:
            if name == "Wd":
                dataset = self._cache().open(paths[f"met:{name}"])
                degrees, valid = read_scaled(dataset, row["hour"] + 1)
                valid &= center_domain
                radians = np.deg2rad(degrees)
                sin_direction = np.zeros(degrees.shape, dtype=np.float32)
                cos_direction = np.zeros(degrees.shape, dtype=np.float32)
                sin_direction[valid] = np.sin(radians[valid])
                cos_direction[valid] = np.cos(radians[valid])
                inputs.extend([
                    self._pad_center_met(sin_direction),
                    self._pad_center_met(cos_direction),
                ])
            else:
                if name in self.config.PHYSICS_FORCING_VARIABLES:
                    dataset = self._cache().open(paths[f"met:{name}"])
                    values, valid = read_scaled(dataset, row["hour"] + 1)
                    valid &= center_domain
                    physical = np.zeros(values.shape, dtype=np.float32)
                    physical[valid] = values[valid]
                    physical_forcing[name] = physical
                    channel, _ = self._normalize_values(
                        values, valid, self.stats["inputs"][name], center_domain
                    )
                else:
                    channel, _ = self._normalized_channel(
                        paths[f"met:{name}"], row["hour"] + 1,
                        self.stats["inputs"][name], center_domain,
                    )
                inputs.append(self._pad_center_met(channel))
        if self.config.ADD_VALID_MASK_CHANNEL:
            inputs.append(domain_mask.astype(np.float32))
        inputs.extend(raw_geometry(raw_values, raw_valid, domain_mask))
        scalars = np.concatenate((
            scalar_features(row),
            metric_basis(mask_dataset, row["center_longitude"], row["center_latitude"]),
        ))
        if self.shadow_history_hours is not None:
            shadow_scalars = self._shadow_scalars(row, mask_dataset)
            scalars = np.concatenate((scalars, shadow_scalars))
            if self.shadow_cache is not None:
                # One extra channel; the model strips it (see shadow_cache.py).
                inputs.append(self.shadow_cache.channel(row, shadow_scalars))

        targets, target_masks = [], []
        for name in (self.config.TARGET_VARIABLES if getattr(self, "read_targets", True) else []):
            channel, valid = self._normalized_channel(
                paths[f"target:{name}"], row["target_band"],
                self.stats["targets"][name], center_domain,
            )
            targets.append(channel)
            target_masks.append(valid)

        return {
            "inputs": torch.from_numpy(np.stack(inputs)),
            "scalars": torch.from_numpy(scalars),
            "targets": torch.from_numpy(np.stack(targets)) if targets else torch.empty(0),
            "target_masks": torch.from_numpy(np.stack(target_masks)) if target_masks else torch.empty(0, dtype=torch.bool),
            "physics_forcing": torch.from_numpy(np.stack([
                physical_forcing[name] for name in self.config.PHYSICS_FORCING_VARIABLES
            ])),
            "tree_mask": torch.from_numpy(tree_mask),
            "index": torch.tensor(index, dtype=torch.int64),
            "hour": torch.tensor(row["hour"], dtype=torch.int64),
        }

    def _shadow_scalars(self, row: dict, reference) -> np.ndarray:
        """[pixel metres, alt/az(h), alt/az(h-1), ...] in degrees, SOLWEIG convention.

        Hours before 00 of the same date are night (no shadow, no lag source).
        Any other missing hour is a manifest error, never silently filled.
        """
        units = (reference.crs.linear_units or "").lower() if reference.crs else ""
        if units not in {"metre", "meter", "metres", "meters", "m"}:
            raise ValueError(f"A metre-based projected CRS is required, got {units!r}")
        values = [float(reference.transform.a)]
        for lag in range(int(self.shadow_history_hours) + 1):
            hour = row["hour"] - lag
            if hour < 0:
                values.extend((-90.0, 0.0))
                continue
            key = (row["city"], row["date"], row["sample_id"], hour)
            if key not in self._sun:
                raise KeyError(f"Shadow history: no manifest row for {key}")
            values.extend(self._sun[key])
        return np.asarray(values, dtype=np.float32)

    def row(self, index: int) -> dict:
        return self.rows[index]
