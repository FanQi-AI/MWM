from typing import Dict, List

import torch
from torch.utils.data import DataLoader


@torch.no_grad()
def batch_metrics(recon: torch.Tensor, target: torch.Tensor, threshold: float) -> Dict[str, float]:
    pred_onset = recon[..., 0] >= threshold
    pred_sustain = recon[..., 1] >= threshold
    pred_active = pred_onset | pred_sustain
    true_active = (target[..., 0] > 0) | (target[..., 1] > 0)

    tp = (pred_active & true_active).sum().item()
    fp = (pred_active & ~true_active).sum().item()
    fn = (~pred_active & true_active).sum().item()

    precision = tp / max(1.0, tp + fp)
    recall = tp / max(1.0, tp + fn)
    f1 = (2.0 * precision * recall) / max(1e-8, precision + recall)

    active_mask = true_active.to(dtype=recon.dtype)
    active_count = active_mask.sum().item()
    if active_count > 0:
        active_velocity_mae = ((recon[..., 2] - target[..., 2]).abs() * active_mask).sum().item() / active_count
    else:
        active_velocity_mae = 0.0

    pred_density = pred_active.to(dtype=recon.dtype).mean().item()
    true_density = true_active.to(dtype=recon.dtype).mean().item()

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "active_velocity_mae": float(active_velocity_mae),
        "pred_density": float(pred_density),
        "true_density": float(true_density),
    }


@torch.no_grad()
def evaluate_loader(model, loader: DataLoader, device: torch.device, threshold: float) -> Dict[str, float]:
    model.eval()
    agg = {
        "loss": 0.0,
        "activity_bce": 0.0,
        "velocity_l1": 0.0,
        "density_loss": 0.0,
        "sustain_violation": 0.0,
        "smoothness": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "active_velocity_mae": 0.0,
        "pred_density": 0.0,
        "true_density": 0.0,
    }
    steps = 0
    for batch in loader:
        x = batch["segment_tensor"].to(device)
        outputs = model(x)
        metrics = batch_metrics(outputs["recon"], x, threshold)
        agg["loss"] += float(outputs["loss"].item())
        agg["activity_bce"] += float(outputs["activity_bce"].item())
        agg["velocity_l1"] += float(outputs["velocity_l1"].item())
        agg["density_loss"] += float(outputs["density_loss"].item())
        agg["sustain_violation"] += float(outputs["sustain_violation"].item())
        agg["smoothness"] += float(outputs["smoothness"].item())
        for key, value in metrics.items():
            agg[key] += float(value)
        steps += 1

    denom = max(1, steps)
    return {key: value / denom for key, value in agg.items()}


def parse_thresholds(spec: str) -> List[float]:
    out = []
    for part in spec.split(","):
        part = part.strip()
        if part:
            out.append(float(part))
    return out


@torch.no_grad()
def threshold_sweep(model, loader: DataLoader, device: torch.device, thresholds: List[float]) -> List[Dict[str, float]]:
    results = []
    for threshold in thresholds:
        metrics = evaluate_loader(model, loader, device, threshold)
        metrics["threshold"] = threshold
        results.append(metrics)
    return results


def summarize_threshold_sweep(results: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    if not results:
        return {}

    best_f1 = max(results, key=lambda row: row["f1"])
    target_density = results[0]["true_density"]
    matched_density = min(results, key=lambda row: abs(row["pred_density"] - target_density))
    best_precision = max(results, key=lambda row: row["precision"])
    best_recall = max(results, key=lambda row: row["recall"])
    return {
        "best_f1": best_f1,
        "matched_density": matched_density,
        "best_precision": best_precision,
        "best_recall": best_recall,
    }
