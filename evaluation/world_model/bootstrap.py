"""Bootstrap sampling unit is a song; paired contrasts share each draw."""

import numpy as np
from functools import lru_cache


def prf(counts):
    tp, fp, fn = (float(counts[k]) for k in ("tp", "fp", "fn"))
    if min(tp, fp, fn) < 0 or not np.isfinite([tp, fp, fn]).all():
        raise ValueError("Counts must be finite and nonnegative")
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else float(fn == 0),
        "recall": tp / (tp + fn) if tp + fn else float(fp == 0),
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0,
    }


@lru_cache(maxsize=32)
def draws(n, resamples=1000, seed=0):
    if n < 1 or resamples < 1:
        raise ValueError("Nonempty songs and positive bootstrap count required")
    result = np.random.default_rng(seed).integers(0, n, (resamples, n))
    result.setflags(write=False)
    return result


def event_ci(song_counts, *, reference=None, resamples=1000, seed=0):
    songs = sorted(song_counts)
    if reference is not None and songs != sorted(reference):
        raise ValueError("Paired song IDs must match exactly")
    ix = draws(len(songs), resamples, seed)

    def calculate(rows):
        a = np.array(
            [[rows[s][k] for k in ("tp", "fp", "fn")] for s in songs], dtype=float
        )
        tp, fp, fn = a[ix].sum(axis=1).T

        def divide(num, den, empty):
            return np.divide(num, den, out=empty.astype(float), where=den != 0)

        return np.column_stack(
            (
                divide(tp, tp + fp, fn == 0),
                divide(tp, tp + fn, fp == 0),
                divide(2 * tp, 2 * tp + fp + fn, np.ones_like(tp)),
            )
        )

    values = calculate(song_counts)
    if reference is not None:
        values -= calculate(reference)
    return {
        name: np.quantile(values[:, i], [0.025, 0.5, 0.975]).tolist()
        for i, name in enumerate(("precision", "recall", "f1"))
    }


def scalar_ci(song_values, *, reference=None, resamples=1000, seed=0):
    if reference is not None and set(song_values) != set(reference):
        raise ValueError("Paired song IDs must match exactly")
    songs = [
        s
        for s in sorted(song_values)
        if song_values[s] is not None
        and (reference is None or reference[s] is not None)
    ]
    if not songs:
        return {"mean": None, "ci95": None, "valid_songs": 0}
    a = np.array([song_values[s] for s in songs], dtype=float)
    if reference is not None:
        a -= np.array([reference[s] for s in songs])
    if not np.isfinite(a).all():
        raise ValueError(
            "Nonfinite structural metric; use None for undefined statistics"
        )
    distribution = a[draws(len(songs), resamples, seed)].mean(axis=1)
    return {
        "mean": float(a.mean()),
        "ci95": np.quantile(distribution, [0.025, 0.5, 0.975]).tolist(),
        "valid_songs": len(songs),
    }
