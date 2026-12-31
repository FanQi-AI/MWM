"""Canonical decoding and paired rollout metrics for E4."""

import hashlib
import numpy as np
import torch
import torch.nn.functional as F
from .events import ROLES, extract_events
from .exact import exact_metrics
from .change import change_metrics
from .objective import objective_metrics


def probability_masks(probability):
    """Full decoder sigmoid precedes thresholding, matching official decoding."""
    if not torch.isfinite(probability).all():
        raise ValueError("Nonfinite decoder probabilities")
    onset = probability[..., 0] >= 0.5
    active = onset | (probability[..., 1] >= 0.5)
    return (
        torch.stack((onset, active), -1)
        .permute(0, 2, 1, 3, 4, 5)
        .reshape(-1, 6, 128, 128, 2)
        .cpu()
        .numpy()
    )


def masks_from_gt(grid):
    grid = grid.astype(np.float32) / np.float32(127.0)
    onset = grid[..., 0] > 0.5
    return (
        np.stack((onset, onset | (grid[..., 1] > 0.5)), -1)
        .transpose(1, 0, 2, 3, 4)
        .reshape(6, 128, 128, 2)
    )


def events_from_masks(masks):
    channels = np.zeros((*masks.shape[:-1], 3), dtype=bool)
    channels[..., :2] = masks
    return extract_events(channels, prediction=True)


def score_record(model, wid, sample, h, scope, pred, gt, current, protocol, latent):
    result = objective_metrics(
        pred,
        gt,
        role_names=ROLES,
        harmonic_roles=protocol["harmonic_roles"],
        epsilon=protocol["epsilon"],
        histogram_smoothing=protocol["histogram_smoothing"],
        steps_per_bar=16,
    )
    events = exact_metrics(pred, gt)
    events.update(change_metrics(current, gt, pred))
    # Density/polyphony and repeated phrase guards remain separate quantities.
    scalars = result["scalars"]
    for side, e in (("pred", pred), ("gt", gt)):
        bars = e.time_steps / 16
        scalars[f"onset_density_{side}"] = float(e.onset.sum() / bars)
        scalars[f"activity_density_{side}"] = float(e.activity.sum() / bars)
        scalars[f"mean_polyphony_{side}"] = float(e.activity.sum() / e.time_steps)
        scalars[f"mean_active_roles_{side}"] = float(e.activity.any(-1).sum(0).mean())
    row = dict(
        model=model,
        window_id=wid,
        song_id=wid.split(":")[0],
        sample_id=sample,
        horizon=h,
        scope=scope,
        target_hash=hashlib.sha256(
            gt.onset.tobytes() + gt.activity.tobytes()
        ).hexdigest(),
        scalars=scalars,
        per_role=result["per_role"],
        events=events,
        latent=latent,
    )
    return row, result["arrays"]


def diagnostics(
    world, predicted, target, previous_pred, previous_gt, output=None, state=None
):
    norm = lambda z: world.normalize_latent(z)[..., 1280:].double().flatten(1)
    p, g, c, prior = map(norm, (predicted, target, previous_pred, previous_gt))
    d, dg = p - c, g - prior
    rms = lambda x: x.square().mean(-1).sqrt()
    ratio = (rms(p) + 1e-12) / (rms(g) + 1e-12)
    values = {
        "state_mse_standardized": (p - g).square().mean(-1),
        "delta_cosine": F.cosine_similarity(d, dg, dim=-1),
        "delta_norm_ratio": rms(d) / (rms(dg) + 1e-12),
        "delta_rms": rms(d),
        "true_delta_rms": rms(dg),
        "V_pred": rms(p),
        "V_gt": rms(g),
        "C": ratio,
        "EC": ratio.log().abs(),
        "mean_alignment": F.cosine_similarity(d, -c, dim=-1),
    }
    if output is not None:
        values["slow_correction_rms"] = rms(
            (output.adapted_slow - output.raw_slow).double().flatten(1)
        )
        values["bhc_memory_rms"] = (
            torch.zeros(len(p), device=p.device)
            if state.bhc_memory is None
            else rms(state.bhc_memory.double().flatten(1))
        )
    return [
        {key: float(value[i]) for key, value in values.items()} for i in range(len(p))
    ]
