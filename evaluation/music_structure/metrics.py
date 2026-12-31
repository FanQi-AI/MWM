"""Chance-corrected groove consistency and reference-relative scale consistency."""
from __future__ import annotations

import math
import numpy as np

PROTOCOL = "music-structure"
SCALES = np.array([
    [pc in {(root + interval) % 12 for interval in intervals} for pc in range(12)]
    for root in range(12)
    for intervals in ((0, 2, 4, 5, 7, 9, 11), (0, 2, 3, 5, 7, 8, 10))
], dtype=bool)


def validate_features(onsets, pitch_class_counts):
    g = np.asarray(onsets)
    c = np.asarray(pitch_class_counts)
    if (g.ndim != 2 or g.shape[0] < 2 or g.shape[1] != 16
            or g.dtype.kind not in "biuf" or not np.isfinite(g).all()
            or not np.isin(g, [0, 1]).all()):
        raise ValueError("onsets must be a binary [B,16] array with B >= 2")
    if (c.shape != (12,) or c.dtype.kind not in "iuf"
            or not np.isfinite(c).all() or (c < 0).any()
            or not np.equal(c, np.floor(c)).all()):
        raise ValueError("pitch_class_counts must contain 12 nonnegative integer counts")
    return g.astype(bool), c.astype(np.float64)


def groove_metrics(onsets):
    g, _ = validate_features(onsets, np.zeros(12, dtype=int))
    left, right = g[:-1], g[1:]
    p, q = left.mean(axis=1), right.mean(axis=1)
    observed = (left == right).mean(axis=1)
    chance = p * q + (1 - p) * (1 - q)
    denominator = 1 - chance
    # Empty/empty and saturated/saturated pairs have no informative pattern.
    # Keep them in the fixed B-1 denominator with contribution zero.
    kappa = np.divide(observed - chance, denominator,
                      out=np.zeros_like(observed), where=denominator > 0)
    informative = (p > 0) & (p < 1) & (q > 0) & (q < 1)
    return {
        "gc_kappa": float(kappa.mean()),
        "gc_adjacent_cell_legacy": float(1 - np.mean(g.ravel()[1:] != g.ravel()[:-1])),
        "gc_adjacent_bar_uncorrected": float(observed.mean()),
        "onset_grid_density": float(g.mean()),
        "silent_bar_fraction": float((~g.any(axis=1)).mean()),
        "saturated_bar_fraction": float(g.all(axis=1).mean()),
        "informative_bar_pair_fraction": float(informative.mean()),
    }


def pitch_metrics(counts):
    _, c = validate_features(np.zeros((2, 16), dtype=bool), counts)
    total = float(c.sum())
    if not total:
        return {"scale_coverage": None, "pitch_entropy_nats": None,
                "effective_pitch_classes": None, "pitched_event_count": 0}
    p = c[c > 0] / total
    entropy = float(-np.sum(p * np.log(p)))
    return {"scale_coverage": float((SCALES @ c).max() / total),
            "pitch_entropy_nats": entropy,
            "effective_pitch_classes": math.exp(entropy),
            "pitched_event_count": int(total)}


def score_window(pred_onsets, pred_counts, ref_onsets, ref_counts):
    pg, pc = validate_features(pred_onsets, pred_counts)
    rg, rc = validate_features(ref_onsets, ref_counts)
    if pg.shape != rg.shape:
        raise ValueError("Prediction and reference must cover the same number of bars")
    pred, ref = pitch_metrics(pc), pitch_metrics(rc)
    if ref["pitched_event_count"] == 0:
        # Reference defines eligibility, identically for every method.
        diversity = corrected = None
    elif pred["pitched_event_count"] == 0:
        # A silent/drum-only prediction of a pitched reference remains scored.
        diversity = corrected = 0.0
    else:
        diversity = math.exp(-abs(pred["pitch_entropy_nats"] - ref["pitch_entropy_nats"]))
        corrected = pred["scale_coverage"] * diversity
    return {**groove_metrics(pg), **pred,
            "pitch_diversity_match": diversity, "sc_diversity": corrected,
            "reference_scale_coverage": ref["scale_coverage"],
            "reference_effective_pitch_classes": ref["effective_pitch_classes"],
            "reference_pitched_event_count": ref["pitched_event_count"],
            "reference_gc_kappa": groove_metrics(rg)["gc_kappa"]}
