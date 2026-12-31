"""Fixed-objective codec experiments and shared whole-split evaluation."""

from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from music_world_model.evaluation.codec import (
    global_metrics,
    finalize_metrics,
    count_metrics,
)
from music_world_model.representations.schema import CANONICAL_TRACKS

LOSS_WEIGHTS = dict(onset=1.0, sustain=0.75, density=2.0, velocity=1.0)
DENSITY_NAMES = ("0-4", "(4,8]", "(8,16]", "(16,32]", ">32")


def loss_parts(logits, x):
    p = logits.sigmoid()
    active = x[..., :2].amax(-1) > 0.5
    return {
        "onset": F.binary_cross_entropy_with_logits(
            logits[..., 0], x[..., 0], pos_weight=x.new_tensor(8.0)
        ),
        "sustain": F.binary_cross_entropy_with_logits(
            logits[..., 1], x[..., 1], pos_weight=x.new_tensor(4.0)
        ),
        "density": (p[..., :2].amax(-1) - active.float()).abs().mean(),
        "velocity": ((p[..., 2] - x[..., 2]).abs() * active).sum()
        / active.sum().clamp_min(1),
    }


def objective(logits, x):
    parts = loss_parts(logits, x)
    return sum(parts[k] * v for k, v in LOSS_WEIGHTS.items())


@torch.no_grad()
def evaluate(model, data, device, batch_size=32, diagnostics=False):
    model.eval()
    acc = None
    loss_sum = defaultdict(float)
    counts = defaultdict(lambda: np.zeros((2, 3), np.int64))
    sizes = defaultdict(int)
    note_counts = defaultdict(int)
    batch_f1 = []
    for start in range(0, len(data), batch_size):
        x = torch.from_numpy(
            np.array(data[start : start + batch_size], dtype=np.float32) / 127
        ).to(device)
        logits = model(x)["logits"]
        acc = global_metrics(logits, x, acc)
        active = x[..., :2].amax(-1) > 0.5
        parts = loss_parts(logits, x)
        n_active = int(active.sum())
        n_cells = x[..., 0].numel()
        for k, v in parts.items():
            loss_sum[k] += float(v) * (n_active if k == "velocity" else n_cells)
        loss_sum["active"] += n_active
        loss_sum["cells"] += n_cells
        if diagnostics:
            m = finalize_metrics(global_metrics(logits, x))
            batch_f1.append([m["onset_f1"], m["activity_f1"]])
            prob = logits.sigmoid()
            ps = [prob[..., 0] >= 0.5, prob[..., :2].amax(-1) >= 0.5]
            ts = [x[..., 0] > 0.5, active]

            def add(name, pp, tt, n):
                counts[name] += np.array(
                    [
                        [
                            (p & t).sum().item(),
                            (p & ~t).sum().item(),
                            (~p & t).sum().item(),
                        ]
                        for p, t in zip(pp, tt)
                    ],
                    np.int64,
                )
                sizes[name] += n

            density = ts[0].sum((1, 2, 3)) / 2
            bounds = [
                density <= 4,
                (density > 4) & (density <= 8),
                (density > 8) & (density <= 16),
                (density > 16) & (density <= 32),
                density > 32,
            ]
            for name, mask in zip(DENSITY_NAMES, bounds):
                add(
                    "density/" + name,
                    [p[mask] for p in ps],
                    [t[mask] for t in ts],
                    int(mask.sum()),
                )
            # Density measures onsets; polyphony separately measures simultaneous active pitches.
            poly = active[:, [0, 1, 2, 4, 5]].sum((1, 3)).amax(1)
            for name, mask in [
                ("0-1", poly <= 1),
                ("2-4", (poly >= 2) & (poly <= 4)),
                ("5-8", (poly >= 5) & (poly <= 8)),
                (">8", poly > 8),
            ]:
                add(
                    "polyphony/" + name,
                    [p[mask] for p in ps],
                    [t[mask] for t in ts],
                    int(mask.sum()),
                )
            for role, name in enumerate(CANONICAL_TRACKS):
                add(
                    "track/" + name,
                    [p[:, role] for p in ps],
                    [t[:, role] for t in ts],
                    len(x),
                )
                note_counts[name] += int(ts[0][:, role].sum())
            for lo in range(0, 32, 8):
                add(
                    f"time/{lo}-{lo+7}",
                    [p[:, :, lo : lo + 8] for p in ps],
                    [t[:, :, lo : lo + 8] for t in ts],
                    len(x),
                )
            for time in [0, 1, 15, 16, 30, 31]:
                add(
                    f"boundary/{time}",
                    [p[:, :, time : time + 1] for p in ps],
                    [t[:, :, time : time + 1] for t in ts],
                    len(x),
                )
    result = finalize_metrics(acc)
    result["loss_parts"] = {
        k: loss_sum[k] / max(1, loss_sum["active" if k == "velocity" else "cells"])
        for k in LOSS_WEIGHTS
    }
    result["loss"] = sum(result["loss_parts"][k] * v for k, v in LOSS_WEIGHTS.items())
    if diagnostics:
        result["strata"] = {
            k: {
                "segments": sizes[k],
                **{
                    name: count_metrics(*v[i])
                    for i, name in enumerate(["onset", "activity"])
                },
            }
            for k, v in counts.items()
        }
        result["track_note_count"] = dict(note_counts)
        result["track_notes_per_bar"] = {
            k: v / (2 * len(data)) for k, v in note_counts.items()
        }
        result["mean_batch_f1_diagnostic_only"] = np.mean(batch_f1, axis=0).tolist()
    return result
