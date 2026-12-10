"""Optional precomputed SOLWEIG ground shadow (lossless; results are bit-identical).

The exact shadow is a pure function of the raw geometry window and the sun
position, has no learnable part and receives no gradient, yet without a cache the
model recomputes it for every sample, every hour h..h-K, every epoch; that ray
march dominates a training step. scripts/precompute_shadow_cache.py runs it once
per (city, date, sample_id, hour) with the very same function and stores the result.

SOLWEIG ground shadow (after clamp to [0, 1]) takes exactly three values:
0 (building shadow), tau (sunlit but under canopy; 1 - (1 - transmissivity)
in float32) and 1 (sunlit). They are stored losslessly as codes 0/1/2 in uint8,
so a cached run sees bit-identical shadow maps and results do not change.

Layout under the cache root (independent of any benchmark manifest):
    cache_info.json                         algorithm + parameters; must match
    <city>/<date>/<sample_id>.npy           uint8 (24, n, n) codes, night = 0
    <city>/<date>/<sample_id>.sun.npy       float32 (24, 3) altitude, azimuth, pixel m
The .sun.npy file is checked against the manifest row on every read, so a cache
built from other sun positions or another raster grid fails loudly.

Transport: the dataset appends ONE extra spatial channel holding, in the centre
n x n, sum_k code(h-k) * 3**k (exact small integers in float32). The model
strips it, decodes it and skips the ray march. Without the channel the model
computes the shadow itself, exactly as before (paired scenarios, diagnostics).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .solar_shadow import geometry_from_raw, solweig_ground_shadow

FORMAT = "solweig-ground-shadow-codes-v1"
HOURS = 24
BASE_SCALARS = 16  # scalars12 + metric basis4, before pixel size and sun history


def algorithm_hash() -> str:
    return hashlib.sha256((Path(__file__).with_name("solar_shadow.py")).read_bytes()).hexdigest()


def cache_info(trunk_ratio, transmissivity, context_size, target_size) -> dict:
    return dict(format=FORMAT, solar_shadow_sha256=algorithm_hash(),
                trunk_ratio=float(trunk_ratio), tree_transmissivity=float(transmissivity),
                context_size=int(context_size), target_size=int(target_size))


def info_from_config(config) -> dict:
    return cache_info(config.V7_TRUNK_RATIO, config.V7_TREE_TRANSMISSIVITY,
                      config.CONTEXT_SIZE, config.PATCH_SIZE)


def check_info(root, expected: dict) -> None:
    path = Path(root) / "cache_info.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing: build the shadow cache first, "
                                "or set V7_SHADOW_CACHE_ROOT = None in config.py")
    found = json.loads(path.read_text())
    if found != expected:
        diff = {k: (found.get(k), v) for k, v in expected.items() if found.get(k) != v}
        raise RuntimeError(f"Shadow cache {root} was built with other settings/code: {diff}")


def file_paths(root, city, date, sample_id):
    folder = Path(root) / city / date
    return folder / f"{sample_id}.npy", folder / f"{sample_id}.sun.npy"


def code_values(transmissivity: float, device=None) -> torch.Tensor:
    """[0, tau, 1] with tau computed by the same float32 expression as SOLWEIG port."""
    one = torch.ones(1, dtype=torch.float32, device=device)
    zero = torch.zeros(1, dtype=torch.float32, device=device)
    tau = (one - (1.0 - zero) * (1.0 - float(transmissivity))).clamp(0.0, 1.0)
    return torch.cat((zero, tau, one))


def ground_shadow(dsm, vegdem, vegdem2, support, altitude, azimuth, pixel,
                  margin: int, target: int, transmissivity: float) -> torch.Tensor:
    """The model's shadow call, shared by the model and the cache builder."""
    with torch.autocast(device_type=dsm.device.type, enabled=False):
        shadow, _, _ = solweig_ground_shadow(dsm, vegdem, vegdem2, support, altitude, azimuth,
                                             pixel, margin, target, transmissivity)
    return shadow.clamp(0.0, 1.0)


def compute(raw, scalars, history, trunk_ratio, transmissivity, context, target):
    """(B, K+1, n, n) shadow for hours h..h-K, and (B, K+1) altitude, from the batch."""
    batch, steps = raw.shape[0], int(history) + 1
    extra = scalars[:, BASE_SCALARS:].float()
    pixel, altitude, azimuth = extra[:, 0], extra[:, 1::2], extra[:, 2::2]
    dsm, vegdem, vegdem2, support = geometry_from_raw(raw.float(), trunk_ratio)
    repeat = lambda x: x[:, None].expand(-1, steps, *x.shape[1:]).reshape(-1, *x.shape[1:])
    margin = (int(context) - int(target)) // 2
    shadow = ground_shadow(repeat(dsm), repeat(vegdem), repeat(vegdem2), repeat(support),
                           altitude.reshape(-1), azimuth.reshape(-1),
                           pixel[:, None].expand(-1, steps).reshape(-1),
                           margin, int(target), transmissivity)
    return shadow.reshape(batch, steps, int(target), int(target)), altitude


def encode(shadow: torch.Tensor, transmissivity: float) -> torch.Tensor:
    """Float shadow -> uint8 codes; refuses any value outside the three exact levels."""
    values = code_values(transmissivity, shadow.device)
    codes = torch.full(shadow.shape, 255, dtype=torch.uint8, device=shadow.device)
    for code in range(3):
        codes[shadow == values[code]] = code
    if bool((codes == 255).any()):
        bad = shadow[codes == 255][:5].tolist()
        raise ValueError(f"Shadow value outside {{0, tau, 1}}: {bad}")
    return codes


def split_channel(spatial: torch.Tensor, expected: int, context: int, target: int):
    """Return (spatial without the cache channel, packed centre or None)."""
    if spatial.shape[1] == expected:
        return spatial, None
    if spatial.shape[1] != expected + 1:
        raise ValueError(f"Expected {expected} or {expected + 1} spatial channels, got {spatial.shape[1]}")
    margin = (int(context) - int(target)) // 2
    packed = spatial[:, expected, margin:margin + target, margin:margin + target]
    return spatial[:, :expected].contiguous(), packed


def decode(packed: torch.Tensor, steps: int, transmissivity: float) -> torch.Tensor:
    """(B, n, n) packed codes -> (B, steps, n, n) float32 shadow."""
    packed = packed.float()
    whole = packed.round()
    if bool((whole != packed).any()) or bool((whole < 0).any()) or bool((whole >= 3 ** steps).any()):
        raise ValueError("Corrupt shadow cache channel (not packed base-3 codes)")
    whole = whole.long()
    codes = torch.stack([(whole // 3 ** k) % 3 for k in range(steps)], 1)
    return code_values(transmissivity, packed.device)[codes]


class ShadowCacheReader:
    """Dataset side: build the packed channel for one manifest row."""

    def __init__(self, root, config):
        self.root = Path(root)
        self.history = int(config.V7_SHADOW_HISTORY_HOURS)
        self.context = int(config.CONTEXT_SIZE)
        self.target = int(config.PATCH_SIZE)
        if 3 ** (self.history + 1) > 2 ** 24:
            raise ValueError("Too many history hours to pack exactly in float32")
        check_info(self.root, info_from_config(config))

    def channel(self, row: dict, shadow_scalars: np.ndarray) -> np.ndarray:
        """shadow_scalars = [pixel, alt(h), az(h), alt(h-1), ...] exactly as fed to the model."""
        codes_path, sun_path = file_paths(self.root, row["city"], row["date"], row["sample_id"])
        if not codes_path.is_file():
            raise FileNotFoundError(f"No cached shadow {codes_path}: build the shadow cache "
                                    "for this manifest, or set V7_SHADOW_CACHE_ROOT = None")
        sun = np.load(sun_path)
        codes = np.load(codes_path, mmap_mode="r")
        if codes.shape != (HOURS, self.target, self.target) or sun.shape != (HOURS, 3):
            raise ValueError(f"Bad shadow cache shapes in {codes_path}")
        pixel = np.float32(shadow_scalars[0])
        packed = np.zeros((self.target, self.target), dtype=np.float32)
        for lag in range(self.history + 1):
            hour = int(row["hour"]) - lag
            if hour < 0:
                continue  # before 00: night, code 0 (the model also returns 0)
            wanted = np.asarray((shadow_scalars[1 + 2 * lag], shadow_scalars[2 + 2 * lag], pixel),
                                dtype=np.float32)
            if not np.array_equal(sun[hour], wanted):
                raise RuntimeError(f"Stale shadow cache {codes_path} hour {hour}: "
                                   f"cached {sun[hour].tolist()} != row {wanted.tolist()}")
            packed += np.asarray(codes[hour], dtype=np.float32) * np.float32(3 ** lag)
        margin = (self.context - self.target) // 2
        return np.pad(packed, ((margin, margin), (margin, margin)))
