"""Precompute the exact SOLWEIG ground shadow for every patch-hour of the manifest, once.

    python scripts/precompute_shadow_cache.py

The shadow depends only on geometry and sun position, so it is computed here once per
(city, date, sample_id, hour) with the same function the model calls
(shade_utci/shadow_cache.py) and stored losslessly as uint8 codes. Training then reads it
and the model skips the ray march; values are bit-identical, so results do not change.
Afterwards set config.V7_SHADOW_CACHE_ROOT = CACHE_ROOT.

- Writes only under CACHE_ROOT; the input rasters are read-only.
- Each file is written to a temporary name and renamed; rerunning skips finished
  patch-days, so the script can be stopped and restarted.
- Several GPUs: run one process per GPU with the same SHARD_COUNT and a different
  SHARD_INDEX (0 .. SHARD_COUNT-1).
- At the end it rebuilds VERIFY_ROWS random rows through the cached dataset and requires
  exact equality with a fresh ray march.
"""
from __future__ import annotations

import os
import random
import shutil
import sys
import time
import zlib
from types import SimpleNamespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

# ============================= EDIT HERE =====================================
CACHE_ROOT = config.REPO_ROOT / "data" / "shadow_cache"
SPLITS = ("train", "val", "test")
SHARD_INDEX = 0           # 0..SHARD_COUNT-1, one process per GPU
SHARD_COUNT = 1
PROBLEMS_PER_CALL = 64    # (date, hour) shadow problems per GPU call for one location
GEOMETRY_WORKERS = 8      # CPU processes reading geometry rasters
VERIFY_ROWS = 64          # exact end-to-end check after this shard finishes (0 = skip)
# =============================================================================

os.environ["CUDA_VISIBLE_DEVICES"] = config.CUDA_VISIBLE_DEVICES


class Geometry:
    """Raw geometry window (4, n, n) and pixel size of one location, via the training dataset."""

    def __init__(self, data, jobs):
        self.data, self.jobs = data, jobs

    def __len__(self):
        return len(self.jobs)

    def __getitem__(self, i):
        key, index = self.jobs[i]
        item = self.data[index]
        base = self.data.input_channels
        return key, item["inputs"][base:base + 4], item["scalars"][16]


def atomic_save(path: Path, array) -> None:
    import numpy as np
    temporary = path.with_name(path.name + f".tmp{os.getpid()}")
    with temporary.open("wb") as stream:
        np.save(stream, array)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def write_info(root: Path, info: dict) -> None:
    import json
    from shade_utci import shadow_cache
    root.mkdir(parents=True, exist_ok=True)
    path = root / "cache_info.json"
    try:
        with path.open("x") as stream:  # first shard creates it; others compare
            json.dump(info, stream, indent=2, sort_keys=True)
    except FileExistsError:
        pass
    shadow_cache.check_info(root, info)


def main():
    if not 0 <= SHARD_INDEX < SHARD_COUNT:
        raise ValueError("Need 0 <= SHARD_INDEX < SHARD_COUNT")
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from shade_utci import shadow_cache
    from shade_utci.dataset import SolweigPatchDataset
    from shade_utci.solar_shadow import geometry_from_raw

    root = Path(CACHE_ROOT)
    write_info(root, shadow_cache.info_from_config(config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("[WARNING] no GPU visible: the ray march runs on the CPU and is slow", flush=True)
    trunk, tau = float(config.V7_TRUNK_RATIO), float(config.V7_TREE_TRANSMISSIVITY)
    context, target = int(config.CONTEXT_SIZE), int(config.PATCH_SIZE)
    margin = (context - target) // 2

    def dataset_for(split, cached):
        split_config = SimpleNamespace(**{k: v for k, v in vars(config).items() if not k.startswith('__')})
        split_config.V7_SHADOW_CACHE_ROOT = root if cached else None
        data = SolweigPatchDataset(split_config, split)
        data.read_targets = False
        return data

    print(f"[SHADOW CACHE] {root}  shard {SHARD_INDEX}/{SHARD_COUNT}  splits {SPLITS}", flush=True)
    print(f"[SPACE] free on {root}: {shutil.disk_usage(root).free / 1e9:.0f} GB "
          f"(need ~{24 * target * target / 1e6:.1f} MB per patch-day)", flush=True)
    shard_rows = []
    for split in SPLITS:
        data = dataset_for(split, cached=False)
        positions = {}
        for index, row in enumerate(data.rows):
            key = (row["city"], row["sample_id"])
            if zlib.crc32(f"{key[0]}|{key[1]}".encode()) % SHARD_COUNT != SHARD_INDEX:
                continue
            entry = positions.setdefault(key, {"index": index, "dates": set()})
            entry["dates"].add(row["date"])
            shard_rows.append((split, index))
        todo = []
        for key, entry in sorted(positions.items()):
            missing = sorted(d for d in entry["dates"]
                             if not shadow_cache.file_paths(root, key[0], d, key[1])[0].is_file())
            if missing:
                todo.append((key, entry["index"], missing))
        days = sum(len(m) for _, _, m in todo)
        print(f"[{split}] {len(positions)} locations in this shard; {days} patch-days to compute", flush=True)
        if not todo:
            continue
        missing_dates = {key: dates for key, _, dates in todo}
        loader = DataLoader(Geometry(data, [(key, index) for key, index, _ in todo]), batch_size=None,
                            shuffle=False, num_workers=GEOMETRY_WORKERS,
                            persistent_workers=False, prefetch_factor=2 if GEOMETRY_WORKERS else None)
        started, last, done_days, problems_done = time.time(), time.time(), 0, 0
        for (city, sample_id), raw, pixel in loader:
            raw = raw[None].to(device)
            pixel = torch.as_tensor(pixel, dtype=torch.float32)
            dsm, vegdem, vegdem2, support = geometry_from_raw(raw.float(), trunk)
            out, sun, problems = {}, {}, []
            for date in missing_dates[(city, sample_id)]:
                out[date] = np.zeros((shadow_cache.HOURS, target, target), dtype=np.uint8)
                sun[date] = np.full((shadow_cache.HOURS, 3), np.nan, dtype=np.float32)
                for hour in range(shadow_cache.HOURS):
                    key = (city, date, sample_id, hour)
                    if key not in data._sun:
                        continue
                    altitude, azimuth = (np.float32(v) for v in data._sun[key])
                    sun[date][hour] = (altitude, azimuth, pixel.item())
                    if altitude > 0:  # night stays code 0, exactly what the model returns
                        problems.append((date, hour, altitude, azimuth))
            for start in range(0, len(problems), PROBLEMS_PER_CALL):
                chunk = problems[start:start + PROBLEMS_PER_CALL]
                p = len(chunk)
                expand = lambda x: x.expand(p, *x.shape[1:])  # noqa: E731
                shadow = shadow_cache.ground_shadow(
                    expand(dsm), expand(vegdem), expand(vegdem2), expand(support),
                    torch.tensor([c[2] for c in chunk], dtype=torch.float32, device=device),
                    torch.tensor([c[3] for c in chunk], dtype=torch.float32, device=device),
                    pixel.to(device).expand(p).contiguous(), margin, target, tau)
                codes = shadow_cache.encode(shadow, tau).cpu().numpy()
                for (date, hour, _, _), plane in zip(chunk, codes):
                    out[date][hour] = plane
            problems_done += len(problems)
            for date in out:
                codes_path, sun_path = shadow_cache.file_paths(root, city, date, sample_id)
                codes_path.parent.mkdir(parents=True, exist_ok=True)
                atomic_save(sun_path, sun[date])
                atomic_save(codes_path, out[date])   # written last: its presence = complete
            done_days += len(out)
            if time.time() - last > 60 or done_days == days:
                last = time.time()
                rate = done_days / max(time.time() - started, 1e-6)
                print(f"[{split}] {done_days}/{days} patch-days, {problems_done} daylight hours, "
                      f"{rate * 3600:.0f} patch-days/h, ~{(days - done_days) / max(rate, 1e-9) / 3600:.1f} h left",
                      flush=True)

    if VERIFY_ROWS and shard_rows:
        print(f"[VERIFY] {VERIFY_ROWS} random rows: cached dataset + decode == fresh ray march", flush=True)
        rng = random.Random(2026 + SHARD_INDEX)
        picks = rng.sample(shard_rows, min(VERIFY_ROWS, len(shard_rows)))
        history = int(config.V7_SHADOW_HISTORY_HOURS)
        readers = {}
        for split, index in picks:
            if split not in readers:
                readers[split] = (dataset_for(split, cached=False), dataset_for(split, cached=True))
            plain, cached = readers[split]
            live, stored = plain[index], cached[index]
            if not torch.equal(stored["inputs"][:-1], live["inputs"]) or not torch.equal(stored["scalars"], live["scalars"]):
                raise RuntimeError(f"Cached dataset changed other inputs for {split} row {index}")
            spatial = stored["inputs"][None].to(device)
            scalars = stored["scalars"][None].to(device)
            expected = plain.input_channels + 4
            stripped, packed = shadow_cache.split_channel(spatial, expected, context, target)
            from_cache = shadow_cache.decode(packed, history + 1, tau)
            fresh, _ = shadow_cache.compute(stripped[:, plain.input_channels:expected], scalars, history,
                                            trunk, tau, context, target)
            if not torch.equal(from_cache, fresh):
                row = plain.rows[index]
                raise RuntimeError(f"Cached shadow differs from ray march: {split} row {index} "
                                   f"{row['city']} {row['date']} {row['sample_id']} h{row['hour']}")
        print(f"[VERIFY] OK: {len(picks)} rows bit-identical", flush=True)
    print("[DONE] shard", SHARD_INDEX, "of", SHARD_COUNT, "->", root, flush=True)


if __name__ == "__main__":
    main()
