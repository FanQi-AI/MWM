"""Five objective metrics from Objective Evaluation Protocol v1.

Every metric is computed for one predicted/recorded-future window. A caller
averages samples within window, windows within song, then songs equally. No
composite score or checkpoint-selection rule is defined here. These metrics
deliberately do not change the earlier rhythm/harmony diagnostic semantics.

Histogram JSD uses base 2, explicitly handles silence, and adds smoothing to
raw counts only when both histograms have mass. RSE and TSSE use the specified
GT-norm denominators; near-zero denominators may produce large finite errors.
"""

from __future__ import annotations

from numbers import Integral, Real

import numpy as np

from .events import CanonicalEvents, ROLES, role_index, validate_compatible


MAIN_METRICS = ("rbde", "rhythm_jsd", "chroma_jsd", "role_structure_error", "tsse")


def _positive(value, name):
    if (
        not isinstance(value, Real)
        or isinstance(value, (bool, np.bool_))
        or not np.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a finite positive scalar")
    return float(value)


def _histogram(value):
    value = np.asarray(value, dtype=np.float64)
    if (
        value.ndim != 1
        or not value.size
        or not np.isfinite(value).all()
        or (value < 0).any()
    ):
        raise ValueError("Histogram must be a finite nonnegative nonempty vector")
    return value


def histogram_jsd(first, second, *, smoothing=1e-8):
    """Return JSD plus mutually exclusive empty/coverage flags.

    Empty/empty has distance zero; exactly one empty has distance one. The
    smoothing operation never creates a uniform distribution from silence.
    """
    smoothing = _positive(smoothing, "smoothing")
    first, second = _histogram(first), _histogram(second)
    if first.shape != second.shape:
        raise ValueError("Compared histograms must have identical dimensions")
    first_empty, second_empty = not first.any(), not second.any()
    flags = {
        "empty_empty": float(first_empty and second_empty),
        "one_empty": float(first_empty != second_empty),
        "both_nonempty": float(not first_empty and not second_empty),
    }
    if first_empty or second_empty:
        return {"jsd": float(first_empty != second_empty), **flags}
    p, q = first + smoothing, second + smoothing
    p, q = p / p.sum(), q / q.sum()
    midpoint = 0.5 * (p + q)
    distance = 0.5 * (
        np.sum(p * np.log2(p / midpoint)) + np.sum(q * np.log2(q / midpoint))
    )
    return {"jsd": float(np.clip(distance, 0.0, 1.0)), **flags}


def role_structure_matrix(pitch_counts, *, smoothing=1e-8):
    """Symmetric role-pair pitch JSD matrix; diagonal is always zero."""
    counts = np.asarray(pitch_counts, dtype=np.float64)
    if (
        counts.ndim != 2
        or counts.shape[0] < 1
        or counts.shape[1] != 128
        or not np.isfinite(counts).all()
        or (counts < 0).any()
    ):
        raise ValueError(
            "Role pitch counts must have shape [R,128] and be nonnegative finite"
        )
    _positive(smoothing, "smoothing")
    matrix = np.zeros((len(counts), len(counts)), dtype=np.float64)
    for i in range(len(counts)):
        for j in range(i + 1, len(counts)):
            matrix[i, j] = matrix[j, i] = histogram_jsd(
                counts[i], counts[j], smoothing=smoothing
            )["jsd"]
    return matrix


def self_similarity(features):
    """Cosine SSM with zero/zero=1, zero/nonzero=0, and diagonal=1."""
    features = np.asarray(features, dtype=np.float64)
    if (
        features.ndim != 2
        or not features.shape[0]
        or not features.shape[1]
        or not np.isfinite(features).all()
    ):
        raise ValueError("Bar features must be a nonempty finite matrix")
    norms = np.linalg.norm(features, axis=1)
    nonzero = norms > 0
    normalized = np.divide(
        features, norms[:, None], out=np.zeros_like(features), where=nonzero[:, None]
    )
    matrix = np.clip(normalized @ normalized.T, -1.0, 1.0)
    matrix[np.ix_(~nonzero, ~nonzero)] = 1.0
    np.fill_diagonal(matrix, 1.0)
    return matrix


def structure_comparison(pred_matrix, gt_matrix, *, epsilon=1e-8):
    """TSSE/SSC from strict upper triangles, excluding the diagonal."""
    epsilon = _positive(epsilon, "epsilon")
    pred, gt = np.asarray(pred_matrix, dtype=np.float64), np.asarray(
        gt_matrix, dtype=np.float64
    )
    if (
        pred.ndim != 2
        or pred.shape[0] != pred.shape[1]
        or pred.shape != gt.shape
        or not np.isfinite(pred).all()
        or not np.isfinite(gt).all()
    ):
        raise ValueError(
            "Compared self-similarity matrices must be finite square matrices of equal size"
        )
    index = np.triu_indices(len(pred), k=1)
    p, g = pred[index], gt[index]
    denominator = float(np.linalg.norm(g))
    error = float(np.linalg.norm(p - g))
    ssc = None
    if len(p) > 1 and np.ptp(p) > 0 and np.ptp(g) > 0:
        p_centered, g_centered = p - p.mean(), g - g.mean()
        correlation_denominator = np.linalg.norm(p_centered) * np.linalg.norm(
            g_centered
        )
        if correlation_denominator > 0:
            ssc = float(
                np.clip(
                    np.dot(p_centered, g_centered) / correlation_denominator, -1.0, 1.0
                )
            )
    return {
        "tsse": error / (denominator + epsilon) if len(p) else None,
        "ssc": ssc,
        "tsse_valid": float(bool(len(p))),
        "ssc_valid": float(ssc is not None),
        "ssm_upper_pair_count": float(len(p)),
        "tsse_gt_norm": denominator,
        "tsse_difference_norm": error,
        "ssc_pred_constant": float(len(p) > 0 and np.ptp(p) == 0),
        "ssc_gt_constant": float(len(g) > 0 and np.ptp(g) == 0),
    }


def _l1_block(values):
    totals = values.sum(axis=1, keepdims=True)
    return np.divide(values, totals, out=np.zeros_like(values), where=totals > 0)


def _features(events, harmonic, steps_per_bar):
    roles, time, pitches = events.onset.shape
    bars = time // steps_per_bar
    onset = events.onset.reshape(roles, bars, steps_per_bar, pitches)
    activity = events.activity.reshape(roles, bars, steps_per_bar, pitches)
    # Shape [bar,role]: per-bar density has a denominator of one bar.
    role_onset = onset.sum(axis=(2, 3)).T.astype(np.float64)
    role_activity = activity.sum(axis=(2, 3)).T.astype(np.float64)
    rhythm = onset.sum(axis=(0, 3)).astype(np.float64)
    pitch = (
        activity[np.asarray(harmonic, dtype=int)].sum(axis=(0, 2)).astype(np.float64)
    )
    chroma = np.stack(
        [pitch[:, pitch_class::12].sum(axis=1) for pitch_class in range(12)], axis=1
    )
    # Mean active role x pitch cells/frame, including silence. After L1
    # normalization this scalar block indicates activity presence only.
    polyphony = role_activity.sum(axis=1, keepdims=True) / steps_per_bar
    blocks = (chroma, rhythm, role_onset, role_activity, polyphony)
    raw = np.concatenate(blocks, axis=1)
    features = np.concatenate([_l1_block(block) for block in blocks], axis=1)
    return {
        "bar_features": features,
        "bar_features_raw": raw,
        "bar_chroma_counts": chroma,
        "bar_rhythm_counts": rhythm,
        "bar_role_onset_counts": role_onset,
        "bar_role_activity_counts": role_activity,
        "bar_polyphony_mean": polyphony[:, 0],
        "role_pitch_counts": events.activity.sum(axis=1).astype(np.float64),
        "role_rhythm_counts": onset.sum(axis=(1, 3)).astype(np.float64),
        "ssm": self_similarity(features),
    }


def _coverage(rows, prefix):
    result = {f"{prefix}_comparison_count": float(len(rows))}
    for flag in ("empty_empty", "one_empty", "both_nonempty"):
        count = sum(row[flag] for row in rows)
        result[f"{prefix}_{flag}_count"] = float(count)
        result[f"{prefix}_{flag}_fraction"] = count / len(rows) if rows else None
    return result


def objective_metrics(
    pred: CanonicalEvents,
    gt: CanonicalEvents,
    *,
    role_names,
    harmonic_roles,
    epsilon=1e-8,
    histogram_smoothing=1e-8,
    steps_per_bar=16,
):
    """Return JSON-ready per-window scalars, per-role metrics, and arrays.

    ``role_names`` must preserve the existing canonical schema order;
    ``harmonic_roles`` is an explicit sequence of its names or indices.
    The 41-D v1 feature uses exactly 16 steps/bar. Roles with no events still
    contribute equally to role-balanced RBDE and rhythm JSD.
    """
    validate_compatible(pred, gt)
    names = tuple(role_names)
    if names != ROLES:
        raise ValueError("role_names must match the canonical schema order")
    if (
        not isinstance(steps_per_bar, Integral)
        or isinstance(steps_per_bar, (bool, np.bool_))
        or steps_per_bar != 16
        or pred.time_steps % steps_per_bar
    ):
        raise ValueError("Objective v1 requires complete bars of exactly 16 grid steps")
    if isinstance(harmonic_roles, (str, bytes)):
        raise ValueError(
            "harmonic_roles must be an explicit sequence of role names or indices"
        )
    harmonic = tuple(role_index(role) for role in harmonic_roles)
    if any(index is None for index in harmonic) or len(set(harmonic)) != len(harmonic):
        raise ValueError("harmonic_roles must contain unique canonical roles")
    epsilon = _positive(epsilon, "epsilon")
    histogram_smoothing = _positive(histogram_smoothing, "histogram_smoothing")
    bars = pred.time_steps // steps_per_bar
    sides = {
        "pred": _features(pred, harmonic, steps_per_bar),
        "gt": _features(gt, harmonic, steps_per_bar),
    }
    p, g = sides["pred"], sides["gt"]
    density_p, density_g = p["bar_role_activity_counts"].mean(axis=0), g[
        "bar_role_activity_counts"
    ].mean(axis=0)
    errors = np.abs(np.log((density_p + epsilon) / (density_g + epsilon)))
    rhythm_rows = [
        histogram_jsd(ph, gh, smoothing=histogram_smoothing)
        for ph, gh in zip(p["role_rhythm_counts"], g["role_rhythm_counts"])
    ]
    chroma_rows = [
        histogram_jsd(ph, gh, smoothing=histogram_smoothing)
        for ph, gh in zip(p["bar_chroma_counts"], g["bar_chroma_counts"])
    ]
    per_role = {}
    for index, name in enumerate(names):
        per_role[name] = {
            "rbde": float(errors[index]),
            "activity_density_pred": float(density_p[index]),
            "activity_density_gt": float(density_g[index]),
            "activity_density_ratio": float(
                (density_p[index] + epsilon) / (density_g[index] + epsilon)
            ),
            "activity_pred_empty": float(density_p[index] == 0),
            "activity_gt_empty": float(density_g[index] == 0),
            "rhythm_jsd": rhythm_rows[index]["jsd"],
            **{
                f"rhythm_{flag}": rhythm_rows[index][flag]
                for flag in ("empty_empty", "one_empty", "both_nonempty")
            },
        }
    for side, values in sides.items():
        values["role_structure_matrix"] = role_structure_matrix(
            values["role_pitch_counts"], smoothing=histogram_smoothing
        )
    difference_norm = float(
        np.linalg.norm(
            p["role_structure_matrix"] - g["role_structure_matrix"], ord="fro"
        )
    )
    gt_norm = float(np.linalg.norm(g["role_structure_matrix"], ord="fro"))
    scalars = {
        "rbde": float(errors.mean()),
        "rhythm_jsd": float(np.mean([row["jsd"] for row in rhythm_rows])),
        "chroma_jsd": float(np.mean([row["jsd"] for row in chroma_rows])),
        "role_structure_error": difference_norm / (gt_norm + epsilon),
        "role_structure_gt_norm": gt_norm,
        "role_structure_difference_norm": difference_norm,
        "role_count": float(len(names)),
        "bar_count": float(bars),
        "harmonic_role_count": float(len(harmonic)),
        "rbde_empty_empty_count": float(
            np.count_nonzero((density_p == 0) & (density_g == 0))
        ),
        "rbde_one_empty_count": float(
            np.count_nonzero((density_p == 0) != (density_g == 0))
        ),
        **_coverage(rhythm_rows, "rhythm_jsd"),
        **_coverage(chroma_rows, "chroma_jsd"),
        **structure_comparison(p["ssm"], g["ssm"], epsilon=epsilon),
    }
    # Include empty pair coverage for the role relationship matrices, excluding
    # their forced-zero diagonals. Pitch identity for percussion is MIDI key,
    # not a harmonic register; percussion exclusion applies only to chroma.
    for side, values in sides.items():
        present = values["role_pitch_counts"].sum(axis=1) > 0
        pair_flags = [
            {
                "empty_empty": float(not present[i] and not present[j]),
                "one_empty": float(present[i] != present[j]),
                "both_nonempty": float(present[i] and present[j]),
            }
            for i in range(len(names))
            for j in range(i + 1, len(names))
        ]
        scalars.update(_coverage(pair_flags, f"role_structure_{side}"))
        scalars[f"ssm_{side}_zero_bar_count"] = float(
            np.count_nonzero(~values["bar_features"].any(axis=1))
        )
    arrays = {
        f"{key}_{side}": value.tolist()
        for side, values in sides.items()
        for key, value in values.items()
    }
    arrays["chroma_jsd_per_bar"] = [row["jsd"] for row in chroma_rows]
    arrays["chroma_empty_empty_per_bar"] = [row["empty_empty"] for row in chroma_rows]
    arrays["chroma_one_empty_per_bar"] = [row["one_empty"] for row in chroma_rows]
    return {"scalars": scalars, "per_role": per_role, "arrays": arrays}
