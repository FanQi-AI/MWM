"""Observed prefixes and retrospective action labels from frozen song splits.

Action labels describe observed transitions; they are not randomized
interventions. Only training continuations fit the policy and its support.
"""

import numpy as np
import torch

from ..planning.goal import StructuredGoal
from ..planning.support import instrument_labels


def prefix_batch(dataset, indices, config, device):
    z, u = [], []
    for index in indices:
        row = dataset.windows[int(index)]
        data = dataset._load(row["shard"])
        target = row["target_index"]
        history = row["history_indices"][-config.context_phrases :]
        if len(history) != config.context_phrases or not row["real_prefix"]:
            raise ValueError("Agent training requires complete real-prefix windows")
        valid = [j for j in history if j >= 0]
        if not valid or valid != list(range(valid[0], target)):
            raise ValueError("Prefix indices must precede the target contiguously")
        if not np.all(np.diff(data["start_bars"][valid + [target]]) == 8):
            raise ValueError("Prefix crosses a song gap")
        cz = np.zeros((config.context_phrases, 4, config.latent_dim), np.float32)
        cu = np.zeros((config.context_phrases, 4, 8), np.float32)
        for slot, j in enumerate(history):
            if j >= 0:
                cz[slot], cu[slot] = data["latents"][j], data["controls"][j]
        z.append(cz)
        u.append(cu)
    result = {
        "latents": torch.as_tensor(np.stack(z), device=device),
        "controls": torch.as_tensor(np.stack(u), device=device),
    }
    if not all(torch.isfinite(value).all() for value in result.values()):
        raise ValueError("Prefix values must be finite")
    return result


def transition_targets(dataset, indices, device):
    z, u = [], []
    for index in indices:
        row = dataset.windows[int(index)]
        data = dataset._load(row["shard"])
        z.append(data["latents"][row["target_index"]])
        u.append(data["controls"][row["target_index"]])
    return (
        torch.as_tensor(np.stack(z), dtype=torch.float32, device=device),
        torch.as_tensor(np.stack(u), dtype=torch.float32, device=device),
    )


def observed_actions(dataset, indices):
    """Tempo/240 and source-density deltas plus discrete role changes."""
    rows = []
    for index in indices:
        row = dataset.windows[int(index)]
        if not row["real_prefix"]:
            raise ValueError("Action labels require a real prefix")
        controls = dataset._load(row["shard"])["controls"]
        target = row["target_index"]
        rows.append(controls[target].mean(0) - controls[target - 1].mean(0))
    actions = torch.as_tensor(np.stack(rows), dtype=torch.float32)
    actions[:, 2:] = instrument_labels(actions).to(actions.dtype) - 1
    if not torch.isfinite(actions).all():
        raise ValueError("Action labels must be finite")
    return actions


def action_goals(state, actions, probability=0.5):
    """Hindsight goals with random requested coordinates and explicit holds."""
    mask = torch.rand_like(actions) < probability
    empty = ~mask.any(-1)
    mask[empty, 1] = True
    return StructuredGoal.from_delta(state, actions, mask)
