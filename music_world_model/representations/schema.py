from dataclasses import asdict, dataclass
from typing import Any, Dict, Tuple


CANONICAL_TRACKS: Tuple[str, ...] = (
    "melody",
    "bass",
    "chords",
    "drums",
    "accompaniment",
    "other",
)

STEPS_PER_BAR = 16
BARS_PER_SEGMENT = 2
SEGMENT_STEPS = STEPS_PER_BAR * BARS_PER_SEGMENT
FEATURE_DIM = 128
FEATURE_CHANNELS: Tuple[str, ...] = (
    "onset",
    "sustain",
    "velocity",
)


@dataclass(frozen=True)
class SegmentSpec:
    steps_per_bar: int = STEPS_PER_BAR
    bars_per_segment: int = BARS_PER_SEGMENT
    feature_dim: int = FEATURE_DIM
    feature_channels: Tuple[str, ...] = FEATURE_CHANNELS
    canonical_tracks: Tuple[str, ...] = CANONICAL_TRACKS
    require_four_four: bool = True

    @property
    def segment_steps(self) -> int:
        return self.steps_per_bar * self.bars_per_segment

    @property
    def n_tracks(self) -> int:
        return len(self.canonical_tracks)

    @property
    def n_channels(self) -> int:
        return len(self.feature_channels)


@dataclass
class SegmentExample:
    segment_id: str
    song_id: str
    source_path: str
    split: str
    start_bar: int
    n_bars: int
    start_time: float
    end_time: float
    tempo: float
    note_density: float
    instrumentation_mask: Tuple[int, ...]
    track_names: Tuple[str, ...]
    segment_tensor: Any

    def metadata(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload.pop("segment_tensor", None)
        return payload
