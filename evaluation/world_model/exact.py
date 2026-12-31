"""Exact canonical counts and explicitly secondary one-grid tolerant counts."""

from __future__ import annotations

from collections import defaultdict, deque

import numpy as np

from .events import CanonicalEvents, onset_keys, role_index, validate_compatible


def counts(pred, target) -> dict[str, int]:
    """Integer TP/FP/FN for equal-shaped boolean masks or hashable event sets.

    No precision/F1 empty-set convention is imposed here. Empty/empty yields
    zero counts so the reporting layer can expose support and validity.
    """
    if isinstance(pred, np.ndarray) or isinstance(target, np.ndarray):
        if not isinstance(pred, np.ndarray) or not isinstance(target, np.ndarray):
            raise TypeError(
                "Both count inputs must be masks or both must be event sets"
            )
        if (
            pred.dtype != np.bool_
            or target.dtype != np.bool_
            or pred.shape != target.shape
        ):
            raise ValueError(
                "Count masks must be boolean and have exactly matching shapes"
            )
        return {
            "tp": int(np.count_nonzero(pred & target)),
            "fp": int(np.count_nonzero(pred & ~target)),
            "fn": int(np.count_nonzero(~pred & target)),
        }
    predicted, truth = set(pred), set(target)
    return {
        "tp": len(predicted & truth),
        "fp": len(predicted - truth),
        "fn": len(truth - predicted),
    }


def _maximum_matches(adjacency):
    """Deterministic augmenting paths; every prediction and target used once."""
    match_target, match_pred = {}, {}
    for start in range(len(adjacency)):
        pending = deque([start])
        visited_pred, parent_target = {start}, {}
        free = None
        while pending and free is None:
            pred = pending.popleft()
            for target in adjacency[pred]:
                if target in parent_target:
                    continue
                parent_target[target] = pred
                owner = match_target.get(target)
                if owner is None:
                    free = target
                    break
                if owner not in visited_pred:
                    visited_pred.add(owner)
                    pending.append(owner)
        while free is not None:
            pred = parent_target[free]
            previous = match_pred.get(pred)
            match_pred[pred] = free
            match_target[free] = pred
            free = previous
    return len(match_pred)


def _tolerant_counts(pred_events, target_events, *, duration: bool):
    pred_groups, target_groups = defaultdict(list), defaultdict(list)
    for event in pred_events:
        pred_groups[event[:2]].append(event[2:])
    for event in target_events:
        target_groups[event[:2]].append(event[2:])
    total = 0
    for key in sorted(pred_groups):
        predicted, truth = sorted(pred_groups[key]), sorted(target_groups[key])
        adjacency = [
            [
                j
                for j, target in enumerate(truth)
                if abs(pred[0] - target[0]) <= 1
                and (not duration or abs(pred[1] - target[1]) <= 1)
            ]
            for pred in predicted
        ]
        total += _maximum_matches(adjacency)
    return {
        "tp": total,
        "fp": len(pred_events) - total,
        "fn": len(target_events) - total,
    }


def exact_metrics(
    pred: CanonicalEvents, gt: CanonicalEvents, *, role=None
) -> dict[str, dict[str, int]]:
    """Strict onset/activity/duration plus secondary one-to-one ±1 metrics.

    Exact duration requires role, pitch, onset and duration to match. The
    secondary duration_tolerance_1 requires both |onset difference| <= 1 and
    |duration difference| <= 1, with exact role and pitch. It is not an offset
    tolerance. Activity always retains the exact grid-cell metric. Tolerant
    onset and duration use separate maximum-cardinality bipartite matchings;
    they cannot double-count a target, nor substitute for primary exact scores.
    """
    validate_compatible(pred, gt)
    selected = role_index(role)
    mask = slice(None) if selected is None else selected
    pred_onsets, gt_onsets = onset_keys(pred, selected), onset_keys(gt, selected)
    pred_durations = frozenset(
        event for event in pred.durations if selected is None or event[0] == selected
    )
    gt_durations = frozenset(
        event for event in gt.durations if selected is None or event[0] == selected
    )
    return {
        "onset": counts(pred.onset[mask], gt.onset[mask]),
        "activity": counts(pred.activity[mask], gt.activity[mask]),
        "duration": counts(pred_durations, gt_durations),
        "onset_tolerance_1": _tolerant_counts(pred_onsets, gt_onsets, duration=False),
        "duration_tolerance_1": _tolerant_counts(
            pred_durations, gt_durations, duration=True
        ),
    }
