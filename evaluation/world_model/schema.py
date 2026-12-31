"""Public interface: canonical grids, independent of a dynamics architecture."""
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EvaluationExample:
    song_id: str
    window_id: str
    horizon: int
    current_grid: Any
    gt_future_grid: Any
    predicted_grid: Any
    action: Any = None
    sample_id: str | int | None = None

    def __post_init__(self):
        if not self.song_id or not self.window_id:
            raise ValueError('Nonempty song_id and window_id are required')
        if self.horizon not in (1, 2, 4, 8, 16, 32):
            raise ValueError('Supported terminal phrase horizons: 1,2,4,8,16,32')
