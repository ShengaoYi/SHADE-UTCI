"""Physics-guided losses, strict physical-unit metrics, and checkpoints."""

from __future__ import annotations

import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from .physics import sstr_from_tmrt


def masked_multitask_loss(prediction, target, mask, variable_names, weights):
    total = prediction.sum() * 0.0
    parts, weight_sum = {}, 0.0
    for channel, name in enumerate(variable_names):
        valid = mask[:, channel]
        if not torch.any(valid):
            continue
        loss = F.smooth_l1_loss(prediction[:, channel][valid], target[:, channel][valid], beta=0.5)
        weight = float(weights[name])
        total = total + weight * loss
        weight_sum += weight
        parts[name] = float(loss.detach().item())
    if weight_sum == 0:
        raise RuntimeError("Batch contains no valid target pixels")
    return total / weight_sum, parts


def shade_utci_loss(
    prediction, target, mask, auxiliary, variable_names, target_stats, weights,
    direct_tmrt_weight: float, direct_utci_hint_weight: float,
    sstr_weight: float, range_weight: float,
):
    """SHADE-UTCI loss: primary multi-task loss, direct Tmrt and UTCI supervision,
    absorbed-radiation reconstruction, radiation non-negativity and HSA visibility."""
    supervised, parts = masked_multitask_loss(
        prediction, target, mask, variable_names, weights
    )

    tmrt_index = variable_names.index("TMRT")
    utci_index = variable_names.index("UTCI")
    tmrt_valid = mask[:, tmrt_index]
    utci_valid = mask[:, utci_index]
    if not torch.any(tmrt_valid) or not torch.any(utci_valid):
        raise RuntimeError("No valid UTCI/TMRT pixels for exact UTCI loss")

    tmrt_mean = float(target_stats["TMRT"]["mean"])
    tmrt_std = max(float(target_stats["TMRT"]["std"]), 1.0e-6)
    utci_mean = float(target_stats["UTCI"]["mean"])
    utci_std = max(float(target_stats["UTCI"]["std"]), 1.0e-6)
    tmrt_true = target[:, tmrt_index].float() * tmrt_std + tmrt_mean

    tmrt_direct_normalized = (auxiliary["tmrt_direct"] - tmrt_mean) / tmrt_std
    direct_tmrt = F.smooth_l1_loss(
        tmrt_direct_normalized[tmrt_valid],
        target[:, tmrt_index][tmrt_valid], beta=0.5,
    )
    utci_hint_normalized = (
        auxiliary["utci_direct_hint"] - utci_mean
    ) / utci_std
    direct_utci_hint = F.smooth_l1_loss(
        utci_hint_normalized[utci_valid],
        target[:, utci_index][utci_valid], beta=0.5,
    )

    true_log_sstr = torch.log(sstr_from_tmrt(tmrt_true).clamp_min(1.0))
    sstr_loss = F.smooth_l1_loss(
        auxiliary["log_sstr"][tmrt_valid],
        true_log_sstr[tmrt_valid], beta=0.1,
    )
    components = auxiliary["radiation_components"]
    scales = components.new_tensor(
        [1000.0, 300.0, 600.0, 600.0]
    )[None, :, None, None]
    range_penalty = (F.relu(-components) / scales).square().mean()

    total = (
        supervised
        + float(direct_tmrt_weight) * direct_tmrt
        + float(direct_utci_hint_weight) * direct_utci_hint
        + float(sstr_weight) * sstr_loss
        + float(range_weight) * range_penalty
    )
    parts.update({
        "supervised": float(supervised.detach()),
        "direct_TMRT": float(direct_tmrt.detach()),
        "direct_UTCI_hint": float(direct_utci_hint.detach()),
        "physics_sstr": float(sstr_loss.detach()),
        "radiation_nonnegative": float(range_penalty.detach()),
    })
    if "solar_visibility_logit" in auxiliary:
        i = variable_names.index("Shadow")
        shadow = (target[:, i].float() * float(target_stats["Shadow"]["std"])
                  + float(target_stats["Shadow"]["mean"])).clamp(0, 1)
        losses = []
        for suffix in ("", "16"):
            logit_key = "solar_visibility_logit" + suffix
            if logit_key not in auxiliary:
                continue
            logits = auxiliary[logit_key].float()
            shape = logits.shape[-2:]
            truth = F.adaptive_avg_pool2d(shadow[:, None], shape)[:, 0]
            valid = F.adaptive_avg_pool2d(mask[:, i:i+1].float(), shape)[:, 0] > 0.999
            valid = valid & auxiliary["solar_visibility_valid" + suffix]
            valid = valid & auxiliary["solar_daylight"][:, None, None]
            value = logits.sum() * 0
            if valid.any():
                value = F.binary_cross_entropy_with_logits(logits[valid], truth[valid])
            losses.append(value)
        visibility_loss = torch.stack(losses).mean()
        total = total + auxiliary["solar_visibility_weight"] * visibility_loss
        parts["solar_visibility_bce"] = float(visibility_loss.detach())
    return total, parts


class RunningRegression:
    def __init__(self):
        self.n = 0
        self.sum_error = self.sum_abs = self.sum_sq = 0.0
        self.sum_y = self.sum_y_sq = 0.0

    @staticmethod
    def summarize(prediction, target):
        if target.numel() == 0:
            return None
        prediction, target = prediction.double(), target.double()
        error = prediction - target
        values = torch.stack((
            error.sum(), error.abs().sum(), error.square().sum(),
            target.sum(), target.square().sum()
        )).cpu().tolist()
        return (int(target.numel()), *values)

    def add_summary(self, summary):
        if summary is None:
            return
        n, sum_error, sum_abs, sum_sq, sum_y, sum_y_sq = summary
        self.n += n
        self.sum_error += sum_error
        self.sum_abs += sum_abs
        self.sum_sq += sum_sq
        self.sum_y += sum_y
        self.sum_y_sq += sum_y_sq

    def update(self, prediction, target):
        self.add_summary(self.summarize(prediction, target))

    def compute(self):
        if not self.n:
            return None
        variance = self.sum_y_sq - self.sum_y ** 2 / self.n
        return {
            "Bias": self.sum_error / self.n,
            "MAE": self.sum_abs / self.n,
            "RMSE": math.sqrt(self.sum_sq / self.n),
            "R2": 1.0 - self.sum_sq / variance if variance > 0 else float("nan"),
            "N": self.n,
        }


class MacroAverage:
    def __init__(self):
        self.values = {"Bias": [], "MAE": [], "RMSE": [], "R2": []}

    def add(self, metrics):
        if metrics is None:
            return
        for key in self.values:
            value = metrics[key]
            if math.isfinite(value):
                self.values[key].append(value)

    def compute(self):
        return {
            key: (sum(values) / len(values) if values else float("nan"))
            for key, values in self.values.items()
        } | {"N_patches": len(self.values["MAE"])}


class BinaryConfusion:
    """Streaming classification metrics for the physical 0/1 Shadow field."""

    def __init__(self, threshold: float = 0.5):
        self.threshold = float(threshold)
        self.tp = self.fp = self.fn = self.tn = 0

    def update(self, prediction, target, valid):
        prediction = prediction[valid] >= self.threshold
        target = target[valid] >= self.threshold
        self.tp += int((prediction & target).sum())
        self.fp += int((prediction & ~target).sum())
        self.fn += int((~prediction & target).sum())
        self.tn += int((~prediction & ~target).sum())

    def compute(self):
        precision = self.tp / max(self.tp + self.fp, 1)
        recall = self.tp / max(self.tp + self.fn, 1)
        return {
            "precision": precision,
            "recall": recall,
            "F1": 2.0 * precision * recall / max(precision + recall, 1.0e-12),
            "IoU": self.tp / max(self.tp + self.fp + self.fn, 1),
            "accuracy": (self.tp + self.tn) / max(
                self.tp + self.fp + self.fn + self.tn, 1
            ),
            "TP": self.tp, "FP": self.fp, "FN": self.fn, "TN": self.tn,
        }


def _records(names):
    return {name: RunningRegression() for name in names}


def _computed(records):
    return {name: value for name, record in records.items() if (value := record.compute()) is not None}


class StrictEvaluator:
    """Layered metrics that do not rely only on pooled correlated pixels."""

    def __init__(self, variable_names, target_stats, rows, shadow_threshold=0.5):
        self.names = list(variable_names)
        self.stats = target_stats
        self.rows = rows
        self.shadow_threshold = shadow_threshold
        self.global_records = _records(self.names)
        self.anomaly_records = _records(self.names)
        self.patch_macro = {name: MacroAverage() for name in self.names}
        self.hour_records = {}
        self.city_records = {}
        self.city_hour_records = {}
        self.tile_records = {}
        self.shadow_classification = BinaryConfusion(shadow_threshold)
        focus = [name for name in ("UTCI", "TMRT") if name in self.names]
        self.conditions = {
            label: _records(focus) for label in ("sun", "shade", "tree", "no_tree")
        }

    @torch.no_grad()
    def update(self, prediction, target, mask, indices, hours, tree_mask):
        means = prediction.new_tensor([self.stats[name]["mean"] for name in self.names])[None, :, None, None]
        stds = prediction.new_tensor([self.stats[name]["std"] for name in self.names])[None, :, None, None]
        pred_phys = prediction * stds + means
        true_phys = target * stds + means
        shadow_index = self.names.index("Shadow")
        for batch_index in range(prediction.shape[0]):
            hour = int(hours[batch_index])
            row = self.rows[int(indices[batch_index])]
            city = row["city"]
            tile_key = f"{row['city']}|{row['date']}|{row['source_tile']}"
            hour_set = self.hour_records.setdefault(hour, _records(self.names))
            city_set = self.city_records.setdefault(city, _records(self.names))
            city_hour_set = self.city_hour_records.setdefault(
                f"{city}|h{hour:02d}", _records(self.names)
            )
            tile_set = self.tile_records.setdefault(tile_key, _records(self.names))
            shadow = true_phys[batch_index, shadow_index]
            self.shadow_classification.update(
                pred_phys[batch_index, shadow_index], shadow,
                mask[batch_index, shadow_index],
            )
            conditions = {
                "sun": shadow >= self.shadow_threshold,
                "shade": shadow < self.shadow_threshold,
                "tree": tree_mask[batch_index].bool(),
                "no_tree": ~tree_mask[batch_index].bool(),
            }
            for channel, name in enumerate(self.names):
                valid = mask[batch_index, channel]
                if not torch.any(valid):
                    continue
                pred = pred_phys[batch_index, channel][valid]
                true = true_phys[batch_index, channel][valid]
                summary = RunningRegression.summarize(pred, true)
                for record in (
                    self.global_records[name], hour_set[name], city_set[name],
                    city_hour_set[name], tile_set[name],
                ):
                    record.add_summary(summary)
                patch_record = RunningRegression()
                patch_record.add_summary(summary)
                self.patch_macro[name].add(patch_record.compute())
                self.anomaly_records[name].update(pred - pred.mean(), true - true.mean())
                if name in self.conditions["sun"]:
                    for label, condition in conditions.items():
                        subgroup = valid & condition
                        self.conditions[label][name].update(
                            pred_phys[batch_index, channel][subgroup],
                            true_phys[batch_index, channel][subgroup],
                        )

    def compute(self):
        tile_metrics = {key: _computed(records) for key, records in self.tile_records.items()}
        tile_macro = {name: MacroAverage() for name in self.names}
        for metrics in tile_metrics.values():
            for name, values in metrics.items():
                tile_macro[name].add(values)
        return {
            "global_pixel": _computed(self.global_records),
            "spatial_anomaly": _computed(self.anomaly_records),
            "patch_macro": {name: value.compute() for name, value in self.patch_macro.items()},
            "per_hour": {str(hour): _computed(records) for hour, records in sorted(self.hour_records.items())},
            "per_city": {
                city: _computed(records) for city, records in sorted(self.city_records.items())
            },
            "per_city_hour": {
                key: _computed(records)
                for key, records in sorted(self.city_hour_records.items())
            },
            "source_tile_macro": {name: value.compute() for name, value in tile_macro.items()},
            "conditions": {label: _computed(records) for label, records in self.conditions.items()},
            "shadow_classification": self.shadow_classification.compute(),
            "source_tile_details": tile_metrics,
        }


def atomic_torch_save(payload: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def unwrap_state_dict(model):
    return model.module.state_dict() if hasattr(model, "module") else model.state_dict()
