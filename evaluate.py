"""Evaluate a SHADE-UTCI checkpoint on a split of the manifest (default: the complete test split).

    python evaluate.py

Writes strict_metrics_<split>_latest_<mode>.json (pooled, city, hour, source-tile and
patch-level metrics in physical units) and an hourly CSV under config.EXPERIMENT_ROOT.
"""

from __future__ import annotations

import hashlib
import csv
import json
import math
import os

import config


# =============================================================================
# EDIT HERE
# =============================================================================
GPU_ID = config.CUDA_VISIBLE_DEVICES
# None = config.CHECKPOINT_DIR / "best.pt" (your own training run). For the released
# weights use REPO_ROOT / "weights" / "shade_utci.pt" and set config.STATS_PATH to the
# statistics file shipped with them.
CHECKPOINT_PATH = None
EVALUATION_SPLIT = "test"
QUICK_EVALUATION = False
QUICK_PATCHES_PER_CITY = 16
# Keep a small spatial subset, but evaluate every hour so the hourly report is
# directly comparable with the 24-hour summaries printed during training.
QUICK_HOURS = tuple(range(24))
EVALUATION_BATCH_SIZE = 8  # inference only; reduce to 4 if CUDA OOM
# =============================================================================

os.environ["CUDA_VISIBLE_DEVICES"] = GPU_ID

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from shade_utci.dataset import SolweigPatchDataset
from shade_utci.factory import build_model
from shade_utci.stats import load_stats
from shade_utci.training import StrictEvaluator


def stable_key(value: str) -> str:
    return hashlib.sha256(
        f"evaluate-latest:{config.RANDOM_SEED}:{value}".encode("utf-8")
    ).hexdigest()


def apply_quick_subset(dataset: SolweigPatchDataset):
    if not QUICK_EVALUATION:
        return
    selected = set()
    for city in sorted({row["city"] for row in dataset.rows}):
        patch_keys = sorted({
            (row["city"], row["date"], row["sample_id"])
            for row in dataset.rows if row["city"] == city
        }, key=lambda key: stable_key("|".join(key)))
        selected.update(patch_keys[:QUICK_PATCHES_PER_CITY])
    allowed_hours = set(QUICK_HOURS)
    dataset.rows = [
        row for row in dataset.rows
        if (row["city"], row["date"], row["sample_id"]) in selected
        and row["hour"] in allowed_hours
    ]


def metric_value(values: dict, name: str) -> float:
    """Read a metric without assuming capitalization or its presence.

    This keeps the standalone evaluator compatible with checkpoints/code copied
    from slightly older emulator revisions, some of which did not expose Bias.
    """
    wanted = name.casefold()
    for key, value in values.items():
        if str(key).casefold() == wanted:
            return float(value)
    return float("nan")


def write_hourly_csv(metrics: dict, path):
    fields = ["hour", "variable", "Bias", "MAE", "RMSE", "R2", "N"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for hour, variable_metrics in sorted(
            metrics.get("per_hour", {}).items(), key=lambda item: int(item[0])
        ):
            for variable, values in variable_metrics.items():
                writer.writerow({
                    "hour": int(hour),
                    "variable": variable,
                    **{name: metric_value(values, name) for name in fields[2:]},
                })


def print_metric_line(prefix: str, values: dict, extra: str = ""):
    bias = metric_value(values, "Bias")
    mae = metric_value(values, "MAE")
    rmse = metric_value(values, "RMSE")
    r2 = metric_value(values, "R2")
    bias_text = f"{bias:.4f}" if math.isfinite(bias) else "n/a"
    print(
        f"{prefix}: Bias={bias_text}, MAE={mae:.4f}, RMSE={rmse:.4f}, "
        f"R2={r2:.5f}{extra}"
    )


def main():
    dataset = SolweigPatchDataset(config, EVALUATION_SPLIT)
    apply_quick_subset(dataset)
    if not len(dataset):
        raise RuntimeError(f"No samples in split {EVALUATION_SPLIT!r}")
    patches = len({(row["city"], row["date"], row["sample_id"]) for row in dataset.rows})
    print(
        f"[EVALUATE] mode={'QUICK' if QUICK_EVALUATION else 'FULL'}, "
        f"rows={len(dataset)}, patches={patches}, batch={EVALUATION_BATCH_SIZE}"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    normalization = load_stats(config.STATS_PATH)
    model = build_model(config, dataset, normalization["targets"]).to(device)
    checkpoint_path = CHECKPOINT_PATH or config.CHECKPOINT_DIR / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if checkpoint.get("model_type") != model.MODEL_TYPE:
        raise ValueError("Checkpoint model type differs from configured model")
    if checkpoint.get("target_variables") != config.TARGET_VARIABLES:
        raise ValueError("Checkpoint target schema differs from config.py")
    if checkpoint.get("training_manifest_hash") != normalization.get("training_manifest_hash"):
        raise ValueError("Checkpoint and normalization statistics use different training data: "
                         "use the statistics file that belongs to the checkpoint")
    model.load_state_dict(checkpoint["model"])
    model.eval()

    evaluator = StrictEvaluator(
        config.TARGET_VARIABLES, normalization["targets"], dataset.rows,
        config.SHADOW_THRESHOLD,
    )
    loader_kwargs = dict(
        dataset=dataset, batch_size=EVALUATION_BATCH_SIZE, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=device.type == "cuda",
    )
    if config.NUM_WORKERS > 0:
        loader_kwargs.update(persistent_workers=True, prefetch_factor=2)
    loader = DataLoader(**loader_kwargs)
    with torch.inference_mode():
        for batch in tqdm(loader, desc="Evaluate", dynamic_ncols=True):
            with torch.amp.autocast(
                device_type="cuda", enabled=config.AMP and device.type == "cuda"
            ):
                prediction, _ = model(
                    batch["inputs"].to(device, non_blocking=True),
                    batch["scalars"].to(device, non_blocking=True),
                    batch["physics_forcing"].to(device, non_blocking=True),
                )
            evaluator.update(
                prediction.float(), batch["targets"].to(device),
                batch["target_masks"].to(device), batch["index"], batch["hour"],
                batch["tree_mask"].to(device, non_blocking=True),
            )

    metrics = evaluator.compute()
    mode = "quick" if QUICK_EVALUATION else "full"
    output = config.EXPERIMENT_ROOT / f"strict_metrics_{EVALUATION_SPLIT}_latest_{mode}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    hourly_output = output.with_name(output.stem + "_hourly.csv")
    result = {
        "split": EVALUATION_SPLIT, "evaluation_mode": mode,
        "checkpoint": str(checkpoint_path), "checkpoint_epoch": int(checkpoint["epoch"]),
        "model_type": model.MODEL_TYPE, "rows": len(dataset), "patches": patches,
        "metrics": metrics,
    }
    output.write_text(json.dumps(result, indent=2, allow_nan=True), encoding="utf-8")
    write_hourly_csv(metrics, hourly_output)
    for name in ("UTCI", "TMRT"):
        global_values = metrics["global_pixel"][name]
        anomaly = metrics["spatial_anomaly"][name]
        tile = metrics["source_tile_macro"][name]
        print_metric_line(
            name, global_values,
            extra=(
                f", anomaly_R2={metric_value(anomaly, 'R2'):.5f}, "
                f"tile_macro_MAE={metric_value(tile, 'MAE'):.4f}"
            ),
        )
    print("\nHourly UTCI/TMRT metrics (physical units):")
    for hour, variable_metrics in sorted(
        metrics.get("per_hour", {}).items(), key=lambda item: int(item[0])
    ):
        for name in ("UTCI", "TMRT"):
            if name in variable_metrics:
                print_metric_line(f"  h{int(hour):02d} {name}", variable_metrics[name])
    print(f"[DONE] {output}")
    print(f"[DONE] {hourly_output}")


if __name__ == "__main__":
    main()
