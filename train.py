"""Train SHADE-UTCI from random initialization (restartable). Settings come from config.py.

    python train.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random

import numpy as np

import config
import epoch_resume
os.environ["CUDA_VISIBLE_DEVICES"] = config.CUDA_VISIBLE_DEVICES

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from shade_utci.dataset import SolweigPatchDataset
from shade_utci.factory import build_model
from shade_utci.stats import load_stats
from shade_utci.training import (
    StrictEvaluator, atomic_torch_save, shade_utci_loss, unwrap_state_dict,
)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def selected_rows_hash(rows: list[dict]) -> str:
    keys = sorted(
        f"{row['city']}|{row['date']}|{row['sample_id']}|{int(row['hour']):02d}"
        for row in rows
    )
    return hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest()


def make_loader(dataset, shuffle):
    kwargs = dict(
        dataset=dataset, batch_size=config.BATCH_SIZE, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=torch.cuda.is_available(),
    )
    if shuffle:
        # Fixed order per (seed, epoch) so a run can resume part-way (epoch_resume.py).
        kwargs["sampler"] = epoch_resume.EpochSampler(len(dataset), config.RANDOM_SEED)
    # Worker seeds from their own generator: starting a loader leaves the global RNG alone.
    kwargs["generator"] = torch.Generator().manual_seed(int(config.RANDOM_SEED))
    if config.NUM_WORKERS > 0:
        kwargs.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(**kwargs)


def run_epoch(model, loader, dataset, device, optimizer, scaler, target_stats, training, epoch,
              resume=None, save_mid=None):
    model.train(training)
    evaluator = None if training else StrictEvaluator(
        config.TARGET_VARIABLES, target_stats, dataset.rows, config.SHADOW_THRESHOLD
    )
    loss_sum, batches = 0.0, 0
    part_sums = {}
    total, start = len(loader), 0
    if training:
        total = epoch_resume.total_batches(len(dataset), config.BATCH_SIZE)
        if resume is not None:  # continue part-way through this epoch (mid_epoch.pt)
            start, loss_sum, batches = resume["next_batch"], resume["loss_sum"], resume["batches"]
            part_sums = dict(resume["part_sums"])
        loader.sampler.set_epoch(epoch, start * config.BATCH_SIZE)
    every = epoch_resume.interval(config) if training and save_mid is not None else 0
    context = torch.enable_grad if training else torch.no_grad
    mode = "train" if training else "val"
    progress = tqdm(loader, desc=f"Epoch {epoch:02d} {mode}", dynamic_ncols=True, leave=True,
                    initial=start, total=total)
    accumulation = int(config.GRADIENT_ACCUMULATION_STEPS) if training else 1
    if training:
        optimizer.zero_grad(set_to_none=True)
    with context():
        for batch_index, batch in enumerate(progress, start):
            spatial = batch["inputs"].to(device, non_blocking=True)
            scalars = batch["scalars"].to(device, non_blocking=True)
            forcing = batch["physics_forcing"].to(device, non_blocking=True)
            target = batch["targets"].to(device, non_blocking=True)
            mask = batch["target_masks"].to(device, non_blocking=True)
            with torch.amp.autocast(
                device_type=device.type,
                enabled=config.AMP and device.type == "cuda",
            ):
                prediction, auxiliary = model(spatial, scalars, forcing)
                loss, parts = shade_utci_loss(
                    prediction, target, mask, auxiliary, config.TARGET_VARIABLES,
                    target_stats, config.TARGET_WEIGHTS,
                    config.DIRECT_TMRT_AUX_WEIGHT,
                    config.DIRECT_UTCI_HINT_AUX_WEIGHT,
                    config.PHYSICS_SSTR_WEIGHT,
                    config.RADIATION_RANGE_WEIGHT,
                )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite {mode} loss; components={parts}")
            if training:
                group_start = (batch_index // accumulation) * accumulation
                group_size = min(accumulation, total - group_start)
                scaler.scale(loss / group_size).backward()
                should_step = (
                    (batch_index + 1) % accumulation == 0
                    or (batch_index + 1) == total
                )
                if should_step:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), config.GRADIENT_CLIP_NORM
                    )
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
            loss_sum += float(loss.detach())
            batches += 1
            for name, value in parts.items():
                part_sums[name] = part_sums.get(name, 0.0) + float(value)
            progress.set_postfix(loss=f"{loss_sum / batches:.5f}", refresh=False)
            if every and should_step and (batch_index + 1) % every == 0 and batch_index + 1 < total:
                save_mid(epoch_resume.progress(epoch, batch_index + 1, total, loss_sum, batches,
                                               part_sums, config))
            if evaluator is not None:
                evaluator.update(
                    prediction.detach(), target, mask, batch["index"], batch["hour"],
                    batch["tree_mask"].to(device, non_blocking=True),
                )
    report = evaluator.compute() if evaluator else {}
    report["loss_components"] = {
        name: value / max(batches, 1) for name, value in part_sums.items()
    }
    return loss_sum / max(batches, 1), report


def append_log(epoch, train_loss, val_loss, lr, report):
    config.LOG_CSV.parent.mkdir(parents=True, exist_ok=True)
    exists = config.LOG_CSV.exists()
    row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": lr}
    for section in ("global_pixel", "spatial_anomaly", "patch_macro", "source_tile_macro"):
        for name in ("UTCI", "TMRT"):
            for metric, value in report.get(section, {}).get(name, {}).items():
                if not metric.startswith("N"):
                    row[f"{section}_{name}_{metric}"] = value
    for name, value in report.get("loss_components", {}).items():
        row[f"val_component_{name}"] = value
    with config.LOG_CSV.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def write_hourly_metrics(epoch: int, report: dict) -> None:
    """Write long-format validation metrics for every target and hour."""
    fieldnames = ["epoch", "hour", "variable", "Bias", "MAE", "RMSE", "R2", "N"]
    rows = []
    for hour, variables in sorted(
        report.get("per_hour", {}).items(), key=lambda item: int(item[0])
    ):
        for variable in config.TARGET_VARIABLES:
            if variable not in variables:
                continue
            values = variables[variable]
            rows.append({
                "epoch": epoch,
                "hour": int(hour),
                "variable": variable,
                **{name: values.get(name, float("nan")) for name in fieldnames[3:]},
            })

    epoch_path = config.EPOCH_METRICS_DIR / f"epoch_{epoch:03d}_hourly.csv"
    temporary = epoch_path.with_suffix(epoch_path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, epoch_path)

    combined_exists = config.HOURLY_LOG_CSV.exists()
    with config.HOURLY_LOG_CSV.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not combined_exists:
            writer.writeheader()
        writer.writerows(rows)


def print_epoch_summary(epoch, train_loss, val_loss, report):
    print(f"\n[EPOCH {epoch}] train_loss={train_loss:.6f}  val_loss={val_loss:.6f}")
    for name in ("UTCI", "TMRT"):
        pooled = report["global_pixel"][name]
        anomaly = report["spatial_anomaly"][name]
        patch = report["patch_macro"][name]
        tile = report["source_tile_macro"][name]
        print(
            f"  {name}: global MAE={pooled['MAE']:.4f}, RMSE={pooled['RMSE']:.4f}, "
            f"R2={pooled['R2']:.5f} | anomaly R2={anomaly['R2']:.5f} | "
            f"patch-macro MAE={patch['MAE']:.4f}, R2={patch['R2']:.5f} | "
            f"tile-macro MAE={tile['MAE']:.4f}, R2={tile['R2']:.5f}"
        )
    print("  Hourly validation metrics:")
    for hour, values in sorted(
        report["per_hour"].items(), key=lambda item: int(item[0])
    ):
        parts = []
        for name in ("UTCI", "TMRT"):
            if name not in values:
                continue
            metric = values[name]
            parts.append(
                f"{name} MAE={metric['MAE']:.3f}, "
                f"RMSE={metric['RMSE']:.3f}, R2={metric['R2']:.4f}"
            )
        print(f"    h{int(hour):02d}: " + " | ".join(parts))
    for city, metrics in report.get("per_city", {}).items():
        if "UTCI" in metrics:
            values = metrics["UTCI"]
            print(
                f"  {city} UTCI: MAE={values['MAE']:.4f}, "
                f"RMSE={values['RMSE']:.4f}, R2={values['R2']:.5f}"
            )
    shadow = report.get("shadow_classification", {})
    if shadow:
        print(
            f"  Shadow: F1={shadow['F1']:.4f}, IoU={shadow['IoU']:.4f}, "
            f"precision={shadow['precision']:.4f}, recall={shadow['recall']:.4f}"
        )


def thermal_selection_score(report: dict, target_stats: dict) -> float:
    """Return a scale-independent UTCI/TMRT validation score (lower is better)."""
    variable_scores = []
    for name in ("UTCI", "TMRT"):
        scale = max(float(target_stats[name]["std"]), 1.0e-6)
        global_rmse = float(report["global_pixel"][name]["RMSE"])
        patch_mae = float(report["patch_macro"][name]["MAE"])
        tile_mae = float(report["source_tile_macro"][name]["MAE"])
        values = np.asarray((global_rmse, patch_mae, tile_mae), dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"Non-finite thermal selection metrics for {name}: {values}")
        variable_scores.append(
            (0.50 * global_rmse + 0.25 * patch_mae + 0.25 * tile_mae) / scale
        )
    return float(np.mean(variable_scores))


def main():
    if not config.ACTIVE_MANIFEST_PATH.exists() or not config.STATS_PATH.exists():
        raise FileNotFoundError(
            f"Manifest or statistics missing: {config.ACTIVE_MANIFEST_PATH}, {config.STATS_PATH} "
            "(see README, 'Data layout')"
        )
    seed_everything(config.RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    normalization = load_stats(config.STATS_PATH)
    target_stats = normalization["targets"]
    training_manifest_hash = normalization["training_manifest_hash"]
    train_data = SolweigPatchDataset(config, "train")
    val_data = SolweigPatchDataset(config, "val")
    if not len(train_data):
        raise RuntimeError("Training split is empty")
    if not len(val_data):
        raise RuntimeError("Validation split is empty; the test split is never used for model selection")
    train_loader, val_loader = make_loader(train_data, True), make_loader(val_data, False)
    selected_training_rows_hash = selected_rows_hash(train_data.rows)
    print(
        f"[DATA] split_mode={config.SPLIT_MODE}, "
        f"train_rows={len(train_data)}, val_rows={len(val_data)}, "
        f"micro_batch={config.BATCH_SIZE}, "
        f"grad_accum={config.GRADIENT_ACCUMULATION_STEPS}, "
        f"effective_batch={config.BATCH_SIZE * config.GRADIENT_ACCUMULATION_STEPS}, "
        f"epochs={config.EPOCHS}"
    )

    model = build_model(config, train_data, target_stats).to(device)
    print(f"[MODEL] {model.MODEL_TYPE}; parameters={sum(p.numel() for p in model.parameters()):,}")
    print("[INPUT] base13 + raw geometry4; scalars12 + metric basis4"
          f" + pixel size + sun alt/az for h..h-{config.V7_SHADOW_HISTORY_HOURS}")
    expected_model_type = model.MODEL_TYPE
    latest = config.CHECKPOINT_DIR / "latest.pt"
    mid_path = config.CHECKPOINT_DIR / epoch_resume.NAME
    resume_checkpoint = mid_state = None
    if config.RESUME:
        # mid_epoch.pt if it continues the epoch after latest.pt, else latest.pt
        resume_checkpoint, mid_state = epoch_resume.load(latest, mid_path, device)
    if mid_state is not None:
        epoch_resume.check(mid_state, config, len(train_data))
    if torch.cuda.device_count() > 1:
        print(f"[INFO] DataParallel on {torch.cuda.device_count()} visible GPUs")
        model = torch.nn.DataParallel(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.EPOCHS, eta_min=config.LEARNING_RATE * 0.02
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=config.AMP and device.type == "cuda"
    )
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    config.EPOCH_METRICS_DIR.mkdir(parents=True, exist_ok=True)
    best = config.CHECKPOINT_DIR / "best.pt"
    best_thermal_path = config.CHECKPOINT_DIR / "best_thermal.pt"
    best_composite_path = config.CHECKPOINT_DIR / "best_composite.pt"
    best_shadow_path = config.CHECKPOINT_DIR / "best_shadow.pt"
    start_epoch, stale_epochs = 1, 0
    best_val = best_thermal = float("inf")
    best_shadow_iou = float("-inf")
    if resume_checkpoint is not None:
        checkpoint = resume_checkpoint
        if checkpoint.get("model_type") != expected_model_type:
            raise RuntimeError(
                f"Checkpoint architecture {checkpoint.get('model_type')!r} differs "
                f"from configured {expected_model_type!r}"
            )
        if checkpoint.get("training_manifest_hash") != training_manifest_hash:
            raise RuntimeError("Checkpoint and validated dataset hashes differ")
        if checkpoint.get("selected_training_rows_hash") != selected_training_rows_hash:
            raise RuntimeError("Checkpoint and current training rows differ")
        (model.module if hasattr(model, "module") else model).load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint["epoch"] + 1
        best_val = checkpoint.get("best_val_loss", float("inf"))
        best_thermal = checkpoint.get("best_thermal_score", float("inf"))
        best_shadow_iou = checkpoint.get("best_shadow_iou", float("-inf"))
        stale_epochs = checkpoint.get("thermal_stale_epochs", 0)
        print(
            f"[RESUME] epoch {start_epoch}, best thermal={best_thermal:.6f}, "
            f"best composite={best_val:.6f}"
        )
        if "rng_state" in checkpoint:  # absent in checkpoints written before epoch_resume.py
            epoch_resume.set_rng_state(checkpoint["rng_state"])
        if mid_state is not None:
            print(f"[RESUME] mid-epoch: epoch {start_epoch} from micro-batch "
                  f"{mid_state['next_batch']}/{mid_state['total_batches']}")

    def checkpoint_payload(epoch):
        """latest.pt contents after `epoch` completed epochs (mid_epoch.pt adds its progress)."""
        return {
            "epoch": epoch, "model": unwrap_state_dict(model),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "best_val_loss": best_val,
            "best_thermal_score": best_thermal,
            "best_shadow_iou": best_shadow_iou,
            "thermal_stale_epochs": stale_epochs,
            "stale_epochs": stale_epochs, "model_type": expected_model_type,
            "model_variant": "directional_exact_utci_no_residual",
            "v6_mode": "decoupled",
            "geometry_schema": "base13+raw_building_tree_dem_valid;scalars12+metric_basis4"
                               f"+pixel1+sun_alt_az{2 * (config.V7_SHADOW_HISTORY_HOURS + 1)}",
            "held_out_city": config.ACTIVE_TEST_CITY,
            "split_mode": config.SPLIT_MODE,
            "target_variables": config.TARGET_VARIABLES,
            "input_channels": train_data.input_channels,
            "training_manifest_hash": training_manifest_hash,
            "selected_training_rows_hash": selected_training_rows_hash,
            "pilot_mode": False,
            "context_size": config.CONTEXT_SIZE,
            "target_size": config.PATCH_SIZE,
            "gradient_accumulation_steps": config.GRADIENT_ACCUMULATION_STEPS,
            "warm_start_checkpoint": None,
            "rng_state": epoch_resume.rng_state(),  # restored on resume (dropout)
        }

    def save_mid(state):
        payload = checkpoint_payload(state["epoch"] - 1)
        payload["mid_epoch"] = state
        atomic_torch_save(payload, mid_path)

    for epoch in range(start_epoch, config.EPOCHS + 1):
        resume = mid_state if mid_state is not None and mid_state["epoch"] == epoch else None
        train_loss, _ = run_epoch(model, train_loader, train_data, device, optimizer, scaler, target_stats, True, epoch,
                                  resume, save_mid)
        val_loss, report = run_epoch(model, val_loader, val_data, device, optimizer, scaler, target_stats, False, epoch)
        scheduler.step()
        thermal_score = thermal_selection_score(report, target_stats)
        components = report.get("loss_components", {})
        print("[VAL COMPONENTS] " + ", ".join(
            f"{key}={value:.6f}" for key, value in components.items()
            if key in ("supervised", "solar_visibility_bce", "physics_sstr")
        ))
        thermal_improved = thermal_score < best_thermal
        composite_improved = val_loss < best_val
        shadow_iou = float(report.get("shadow_classification", {}).get("IoU", float("nan")))
        shadow_improved = np.isfinite(shadow_iou) and shadow_iou > best_shadow_iou
        stale_epochs = 0 if thermal_improved else stale_epochs + 1
        best_val = min(best_val, val_loss)
        best_thermal = min(best_thermal, thermal_score)
        if shadow_improved:
            best_shadow_iou = shadow_iou
        report["checkpoint_selection"] = {
            "thermal_score": thermal_score,
            "best_thermal_score": best_thermal,
            "best_composite_loss": best_val,
            "shadow_iou": shadow_iou,
            "best_shadow_iou": best_shadow_iou,
        }
        print_epoch_summary(epoch, train_loss, val_loss, report)
        print(
            f"  Selection: thermal_score={thermal_score:.6f} "
            f"(best={best_thermal:.6f}), composite_loss={val_loss:.6f}"
        )
        metrics_path = config.EPOCH_METRICS_DIR / f"epoch_{epoch:03d}.json"
        metrics_path.write_text(json.dumps(report, indent=2, allow_nan=True), encoding="utf-8")
        write_hourly_metrics(epoch, report)
        payload = checkpoint_payload(epoch)
        atomic_torch_save(payload, latest)
        mid_path.unlink(missing_ok=True)  # this epoch is complete
        if thermal_improved:
            atomic_torch_save(payload, best)
            atomic_torch_save(payload, best_thermal_path)
            print(f"[BEST THERMAL] score={best_thermal:.6f} -> best.pt")
        if composite_improved:
            atomic_torch_save(payload, best_composite_path)
            print(f"[BEST COMPOSITE] val loss={best_val:.6f}")
        if shadow_improved:
            atomic_torch_save(payload, best_shadow_path)
            print(f"[BEST SHADOW] IoU={best_shadow_iou:.6f}")
        append_log(epoch, train_loss, val_loss, optimizer.param_groups[0]["lr"], report)
        if stale_epochs >= config.EARLY_STOPPING_PATIENCE:
            print(f"[EARLY STOP] thermal score did not improve for {stale_epochs} epochs")
            break


if __name__ == "__main__":
    main()
