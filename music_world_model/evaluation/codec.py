"""Split-independent codec metrics.

Acceptance metrics are micro F1 at exact (role, grid time, MIDI pitch).
Note metrics additionally enforce one-to-one matching; event order is irrelevant.
Duration means offset minus onset (not an offset-only tolerance).
Empty/empty note sets score 1; an empty reference with predictions scores 0.
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np


def count_metrics(tp, fp, fn):
    tp, fp, fn = int(tp), int(fp), int(fn)
    den = 2 * tp + fp + fn
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        f1=2 * tp / den if den else 1.0,
        precision=tp / (tp + fp) if tp + fp else float(fn == 0),
        recall=tp / (tp + fn) if tp + fn else float(fp == 0),
    )


def global_metrics(logits, target, acc=None):
    if acc is None:
        acc = dict(tp=[0, 0], fp=[0, 0], fn=[0, 0], vel=0.0, active=0, segments=0)
    p = logits.sigmoid()
    pairs = [
        (p[..., 0] >= 0.5, target[..., 0] > 0.5),
        (
            (p[..., 0] >= 0.5) | (p[..., 1] >= 0.5),
            (target[..., 0] > 0.5) | (target[..., 1] > 0.5),
        ),
    ]
    for i, (pred, true) in enumerate(pairs):
        acc["tp"][i] += (pred & true).sum().item()
        acc["fp"][i] += (pred & ~true).sum().item()
        acc["fn"][i] += (~pred & true).sum().item()
    active = pairs[1][1]
    acc["vel"] += ((p[..., 2] - target[..., 2]).abs() * active).sum().item()
    acc["active"] += active.sum().item()
    acc["segments"] += len(target)
    return acc


def finalize_metrics(acc):
    out = {}
    for i, name in enumerate(("onset", "activity")):
        for key, value in count_metrics(
            acc["tp"][i], acc["fp"][i], acc["fn"][i]
        ).items():
            out[f"{name}_{key}"] = value
    out.update(
        velocity_mae_active=acc["vel"] / max(1, acc["active"]),
        active_cells=acc["active"],
        segments=acc["segments"],
    )
    return out


@dataclass(frozen=True)
class Note:
    role: int
    pitch: int
    onset: float
    offset: float


def match_notes(reference, predicted, onset_tolerance=0.0, duration_tolerance=None):
    """Maximum bipartite matching within exact role/pitch, retaining duplicates.

    Tolerances use the units of the input (audit scripts use sixteenth-note grids).
    No pitch tolerance or chroma substitution is allowed.
    """
    if onset_tolerance < 0 or (
        duration_tolerance is not None and duration_tolerance < 0
    ):
        raise ValueError("Tolerances must be nonnegative")
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching

    refs, preds = defaultdict(list), defaultdict(list)
    for note in reference:
        refs[note.role, note.pitch].append(note)
    for note in predicted:
        preds[note.role, note.pitch].append(note)
    tp = 0
    for key, left in refs.items():
        right = preds.get(key, [])
        if not right:
            continue
        a = np.asarray([(n.onset, n.offset - n.onset) for n in left])
        b = np.asarray([(n.onset, n.offset - n.onset) for n in right])
        edges = np.abs(a[:, None, 0] - b[None, :, 0]) <= onset_tolerance + 1e-7
        if duration_tolerance is not None:
            edges &= np.abs(a[:, None, 1] - b[None, :, 1]) <= duration_tolerance + 1e-7
        tp += int(
            (
                maximum_bipartite_matching(csr_matrix(edges), perm_type="column") >= 0
            ).sum()
        )
    return count_metrics(tp, len(predicted) - tp, len(reference) - tp)


def grid_notes(grid, threshold=0.5):
    """[roles,time,pitch,channels] -> notes, with the MIDI exporter's semantics.

    Activity without an onset starts a note; onsets retrigger sounding notes.
    Contiguous segments must be concatenated on the time axis before calling.
    """
    grid = np.asarray(grid)
    onset = grid[..., 0] >= threshold
    active = onset | (grid[..., 1] >= threshold)
    notes = []
    for role, pitch in zip(*np.nonzero(active.any(axis=1))):
        playing = active[role, :, pitch]
        previous = np.r_[False, playing[:-1]]
        starts = np.flatnonzero(playing & (~previous | onset[role, :, pitch]))
        stops = np.flatnonzero(
            np.r_[False, playing] & np.r_[~playing | onset[role, :, pitch], True]
        )
        if len(starts) != len(stops):
            raise AssertionError("Unbalanced note spans")
        notes.extend(
            Note(int(role), int(pitch), int(s), int(e)) for s, e in zip(starts, stops)
        )
    return notes
