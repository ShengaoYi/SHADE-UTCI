"""GeoTIFF reading helpers with scale/offset and NoData handled correctly."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
import rasterio


def tag_case_insensitive(tags: dict[str, str], name: str, default=None):
    lookup = {str(key).upper(): value for key, value in tags.items()}
    return lookup.get(name.upper(), default)


def band_hour(dataset, band_index: int) -> int:
    tags = dataset.tags(band_index)
    timestamp = tag_case_insensitive(tags, "TIME")
    if not timestamp or "T" not in timestamp:
        raise ValueError(f"{dataset.name}, band {band_index}: missing TIME metadata")
    return int(timestamp.split("T", 1)[1].split(":", 1)[0])


def hour_to_band(dataset) -> dict[int, int]:
    mapping: dict[int, int] = {}
    for band_index in range(1, dataset.count + 1):
        hour = band_hour(dataset, band_index)
        if hour in mapping:
            raise ValueError(f"{dataset.name}: duplicate hour {hour:02d}")
        mapping[hour] = band_index
    return mapping


def read_scaled(dataset, band_index: int) -> tuple[np.ndarray, np.ndarray]:
    """Return physical float values and a finite/non-NoData validity mask."""
    masked = dataset.read(band_index, masked=True)
    raw = masked.astype(np.float32).filled(np.nan)
    scale = float(dataset.scales[band_index - 1] or 1.0)
    offset = float(dataset.offsets[band_index - 1] or 0.0)
    values = raw * scale + offset
    valid = ~np.ma.getmaskarray(masked)
    valid &= np.isfinite(values)
    return values.astype(np.float32, copy=False), valid


class RasterCache:
    """Small per-worker LRU cache of rasterio readers."""

    def __init__(self, max_open: int = 48):
        self.max_open = max_open
        self._datasets: OrderedDict[str, rasterio.io.DatasetReader] = OrderedDict()

    def open(self, path: str | Path):
        key = str(path)
        dataset = self._datasets.pop(key, None)
        if dataset is None:
            dataset = rasterio.open(key)
        self._datasets[key] = dataset
        while len(self._datasets) > self.max_open:
            _, old = self._datasets.popitem(last=False)
            old.close()
        return dataset

    def close(self):
        for dataset in self._datasets.values():
            dataset.close()
        self._datasets.clear()

    def __del__(self):
        self.close()

