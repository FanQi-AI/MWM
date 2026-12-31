"""Canonical six-role grid events, preserving explicit onsets and carry activity.

This module consumes probabilities or normalized target grids, never logits.
Unlike a playable-MIDI renderer, it does not create a note-on for sustain-only
activity at the left boundary or after a gap. Exact onset scoring therefore
retains the established onset-channel semantics. Same-role unison voices are
already merged by the canonical grid and are not reconstructed here.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from music_world_model.representations.schema import CANONICAL_TRACKS


ROLES = tuple(CANONICAL_TRACKS)
DurationEvent = tuple[int, int, int, int]  # role, pitch, onset, duration in grid cells
OnsetKey = tuple[int, int, int]  # role, pitch, onset


def role_index(role: int | str | None) -> int | None:
    """Resolve the canonical schema's role name or index; None means all roles."""
    if role is None:
        return None
    if isinstance(role, str):
        try:
            return ROLES.index(role)
        except ValueError as error:
            raise ValueError(f"Unknown canonical role: {role!r}") from error
    if (
        isinstance(role, Integral)
        and not isinstance(role, (bool, np.bool_))
        and 0 <= role < len(ROLES)
    ):
        return int(role)
    raise ValueError("Role must be a canonical role name or integer index 0..5")


@dataclass(frozen=True, eq=False)
class CanonicalEvents:
    """Read-only masks [6,T,128] and explicit-onset duration events.

    Each duration starts at an actual onset cell. It includes that cell and
    continues until the first inactive cell, the next onset of the same
    role/pitch, or the phrase boundary, whichever occurs first. Duration is
    offset minus onset, with an exclusive offset and minimum duration one.
    Segment boundaries inside a phrase do not split notes.
    """

    onset: np.ndarray
    activity: np.ndarray
    durations: tuple[DurationEvent, ...]

    def __post_init__(self) -> None:
        onset, activity = np.asarray(self.onset), np.asarray(self.activity)
        if (
            onset.ndim != 3
            or onset.shape[0] != len(ROLES)
            or onset.shape[1] < 1
            or onset.shape[2] != 128
        ):
            raise ValueError(
                "Canonical onset/activity masks must have shape [6,T,128], T >= 1"
            )
        if (
            activity.shape != onset.shape
            or onset.dtype != np.bool_
            or activity.dtype != np.bool_
        ):
            raise ValueError(
                "Canonical onset/activity must be boolean arrays of identical shape"
            )
        if np.any(onset & ~activity):
            raise ValueError("Every explicit onset must also be active")
        events = []
        seen = set()
        for item in self.durations:
            if len(item) != 4 or any(
                not isinstance(value, Integral) or isinstance(value, (bool, np.bool_))
                for value in item
            ):
                raise ValueError(
                    "Duration events must be (role,pitch,onset,duration) integer tuples"
                )
            role, pitch, start, duration = map(int, item)
            end = start + duration
            if not (
                0 <= role < len(ROLES)
                and 0 <= pitch < 128
                and 0 <= start < onset.shape[1]
                and duration >= 1
                and end <= onset.shape[1]
            ):
                raise ValueError("Duration event lies outside its canonical phrase")
            key = (role, pitch, start)
            if key in seen or not onset[role, start, pitch]:
                raise ValueError(
                    "Duration events must uniquely start at explicit onset cells"
                )
            if (
                not activity[role, start:end, pitch].all()
                or onset[role, start + 1 : end, pitch].any()
                or (
                    end < onset.shape[1]
                    and activity[role, end, pitch]
                    and not onset[role, end, pitch]
                )
            ):
                raise ValueError(
                    "Duration must end at inactivity, same-pitch retrigger, or phrase boundary"
                )
            seen.add(key)
            events.append((role, pitch, start, duration))
        if len(seen) != int(onset.sum()):
            raise ValueError(
                "Every explicit onset must have exactly one duration event"
            )
        # Do not let a downstream metric silently mutate shared event inputs.
        onset, activity = onset.copy(), activity.copy()
        onset.setflags(write=False)
        activity.setflags(write=False)
        object.__setattr__(self, "onset", onset)
        object.__setattr__(self, "activity", activity)
        object.__setattr__(self, "durations", tuple(sorted(events)))

    @property
    def time_steps(self) -> int:
        return self.onset.shape[1]


def extract_events(
    grid, *, prediction: bool, threshold: float = 0.5
) -> CanonicalEvents:
    """Threshold [4,6,32,128,3] or [6,T,128,3] without applying sigmoid.

    Prediction uses >= threshold; normalized ground truth uses > threshold.
    Activity is onset OR sustain. All three channels must be finite in [0,1];
    boolean channel arrays are accepted. A four-segment phrase is joined in
    temporal order before durations are determined, retaining cross-segment
    sustain. Velocity is validated but does not affect these event metrics.
    """
    if not isinstance(prediction, (bool, np.bool_)):
        raise TypeError("prediction must explicitly be True or False")
    if (
        not isinstance(threshold, Real)
        or isinstance(threshold, (bool, np.bool_))
        or not np.isfinite(threshold)
        or not 0 < threshold < 1
    ):
        raise ValueError("Threshold must be a finite scalar in (0,1)")
    values = np.asarray(grid)
    if values.ndim == 5 and values.shape == (4, len(ROLES), 32, 128, 3):
        values = values.transpose(1, 0, 2, 3, 4).reshape(len(ROLES), 128, 128, 3)
    elif (
        values.ndim != 4
        or values.shape[0] != len(ROLES)
        or values.shape[1] < 1
        or values.shape[2:] != (128, 3)
    ):
        raise ValueError("Expected [4,6,32,128,3] or [6,T,128,3] canonical grid")
    if (
        values.dtype.kind not in "bifu"
        or not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 1).any()
    ):
        raise ValueError(
            "Canonical grid must contain finite probabilities/normalized targets in [0,1], not logits"
        )
    positive = (
        values[..., :2] >= threshold if prediction else values[..., :2] > threshold
    )
    onset = positive[..., 0]
    activity = onset | positive[..., 1]
    events = []
    for role in range(len(ROLES)):
        for pitch in np.flatnonzero(onset[role].any(axis=0)):
            starts = np.flatnonzero(onset[role, :, pitch])
            inactive = np.flatnonzero(~activity[role, :, pitch])
            for i, start in enumerate(starts):
                first_inactive = np.searchsorted(inactive, start, side="right")
                stop = (
                    int(inactive[first_inactive])
                    if first_inactive < len(inactive)
                    else len(activity[role])
                )
                next_start = (
                    int(starts[i + 1]) if i + 1 < len(starts) else len(activity[role])
                )
                events.append(
                    (role, int(pitch), int(start), min(stop, next_start) - int(start))
                )
    return CanonicalEvents(onset, activity, tuple(events))


def onset_keys(
    events: CanonicalEvents, role: int | str | None = None
) -> frozenset[OnsetKey]:
    """Return exact (role,pitch,time) keys, preserving the role index."""
    selected = role_index(role)
    if selected is None:
        return frozenset(
            (int(r), int(p), int(t)) for r, t, p in np.argwhere(events.onset)
        )
    return frozenset(
        (selected, int(p), int(t)) for t, p in np.argwhere(events.onset[selected])
    )


def validate_compatible(*events: CanonicalEvents) -> None:
    if not events or any(not isinstance(value, CanonicalEvents) for value in events):
        raise TypeError("Metrics require CanonicalEvents instances")
    if any(value.onset.shape != events[0].onset.shape for value in events[1:]):
        raise ValueError(
            "Compared canonical events must share role, time, and pitch dimensions"
        )
