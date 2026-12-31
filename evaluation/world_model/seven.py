"""Seven objective metrics on canonical generated and reference grids."""
import numpy as np
from .events import ROLES, extract_events
from .objective import objective_metrics
from evaluation.music_structure.metrics import score_window

METRICS = ('rbde', 'chroma_jsd', 'sc', 'rhythm_jsd', 'gc', 'role_structure_error', 'tsse')
DIRECTIONS = {k: ('max' if k in ('sc', 'gc') else 'min') for k in METRICS}


def musical_features(events):
    onsets = events.onset.any(axis=(0, 2)).reshape(-1, 16)
    # Count explicit onsets and one carry-in event at the window's left edge.
    pitched = [i for i, name in enumerate(ROLES) if name != 'drums']
    counts = events.onset[pitched].sum(axis=(0, 1)).astype(np.int64)
    counts += (events.activity[pitched, 0] & ~events.onset[pitched, 0]).sum(axis=0)
    chroma = np.array([counts[pc::12].sum() for pc in range(12)])
    return onsets, chroma


def seven_metrics(pred, reference):
    base = objective_metrics(pred, reference, role_names=ROLES,
                             harmonic_roles=[r for r in ROLES if r != 'drums'])
    pg, pc = musical_features(pred)
    rg, rc = musical_features(reference)
    extra = score_window(pg, pc, rg, rc)
    base['scalars'].update(sc=extra['sc_diversity'], gc=extra['gc_kappa'])
    base['sc_gc_diagnostics'] = extra
    return base


def score_grids(prediction, reference):
    return seven_metrics(extract_events(prediction, prediction=True),
                         extract_events(reference, prediction=False))
