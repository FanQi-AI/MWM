"""Onset-set transition correctness relative to the observed current grid."""

from .events import CanonicalEvents, onset_keys, validate_compatible
from .exact import counts


def change_metrics(
    current: CanonicalEvents, gt: CanonicalEvents, pred: CanonicalEvents, *, role=None
) -> dict[str, dict[str, int]]:
    """Count added/deleted onsets and prediction similarity to current state.

    C is the real current grid, G the future reference, and P the prediction.
    Addition compares P-C with G-C; deletion compares C-P with C-G.
    persistence_similarity compares P directly with C and is a conservatism
    diagnostic, not future correctness. Keys are exact (role,pitch,time) sets.

    A decoded latent-persistence baseline can differ slightly from C because
    of codec reconstruction. Callers should also report a CurrentCopy identity
    sanity check instead of silently replacing C with decoded persistence.
    """
    validate_compatible(current, gt, pred)
    present, truth, predicted = (
        onset_keys(value, role) for value in (current, gt, pred)
    )
    return {
        "addition": counts(predicted - present, truth - present),
        "deletion": counts(present - predicted, present - truth),
        "persistence_similarity": counts(predicted, present),
    }
