"""Independent reader for the frozen latent phrase cache and audited window index.

Controls are consumed only at this boundary to derive the frozen external
 action. Neither a returned sample nor CoreBatch exposes controls to dynamics.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .state import PhraseState


def file_sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temporary.replace(path)


@dataclass(frozen=True)
class CoreBatch:
    current: PhraseState
    targets: tuple[PhraseState, ...]
    actions: torch.Tensor
    ids: tuple[str, ...]
    songs: tuple[str, ...]
    grids: torch.Tensor | None = None


class CoreDataset:
    """Use windows.jsonl verbatim, including zero-prefix TRAIN windows.

    ``indices`` remain original corpus indices. Filtering real prefixes is an
    explicit evaluation-cohort operation and never changes the training index.
    """
    def __init__(self, root, split, *, preload=False):
        if split not in ('train', 'validation'):
            raise ValueError('Only frozen train/validation splits are supported')
        self.root, self.split = Path(root), split
        self.manifest = read_json(self.root/'manifest.json')
        self.rows = read_json(self.root/split/'index.json')
        self.windows = [json.loads(line) for line in (self.root/split/'windows.jsonl').read_text().splitlines()]
        if not self.windows or len({row['sample_id'] for row in self.windows}) != len(self.windows):
            raise ValueError('Frozen windows must have unique, nonempty IDs')
        names = {row['file'] for row in self.rows}
        for row in self.windows:
            if row['split'] != split or row['shard'] not in names:
                raise ValueError('Window split/shard differs from the frozen index')
            for key in ('codec_sha256', 'extract_sha256'):
                if row[key] != self.manifest[key]:
                    raise ValueError(f'Window provenance differs: {key}')
        self._cache, self._grids = OrderedDict(), OrderedDict()
        self.preload = bool(preload)
        if preload:
            for row in self.rows:
                self._load(row['file'])

    def __len__(self):
        return len(self.windows)

    @property
    def window_ids(self):
        return [row['sample_id'] for row in self.windows]

    @property
    def continuation_indices(self):
        return [i for i, row in enumerate(self.windows) if row['real_prefix']]

    def _load(self, name):
        if name not in self._cache:
            with np.load(self.root/self.split/name, allow_pickle=False) as archive:
                self._cache[name] = {key: archive[key] for key in ('latents', 'controls', 'start_bars')}
            if not self.preload and len(self._cache) > 8:
                self._cache.popitem(last=False)
        self._cache.move_to_end(name)
        return self._cache[name]

    def _grid(self, name):
        if name not in self._grids:
            with np.load(self.root/self.split/name, allow_pickle=False) as archive:
                self._grids[name] = archive['segments']
            if len(self._grids) > 4:
                self._grids.popitem(last=False)
        self._grids.move_to_end(name)
        return self._grids[name]

    def batch(self, indices, device='cpu', *, horizon=1, decoded=False):
        if horizon not in (1, 2, 3, 4) or not len(indices):
            raise ValueError('Batch requires nonempty indices and horizon 1..4')
        current, targets, current_controls, future_controls, grids, ids, songs = [], [], [], [], [], [], []
        for index in indices:
            row = self.windows[int(index)]
            arrays = self._load(row['shard'])
            z, u, bars = arrays['latents'], arrays['controls'], arrays['start_bars']
            t, previous = int(row['target_index']), int(row['current_index'])
            if z.shape[1:] != (4, 10496) or u.shape[1:] != (4, 8):
                raise ValueError('Cache layout differs from frozen latent phrase dimensions')
            if int(bars[t]) != row['position'] or t+5 > len(z):
                raise ValueError('Frozen window position/eligibility changed')
            if not np.all(np.diff(bars[t:t+5]) == 8):
                raise ValueError('A frozen window crosses a discontinuity')
            if previous >= 0 and (previous != t-1 or bars[t]-bars[previous] != 8):
                raise ValueError('Current state is not the preceding contiguous phrase')
            current.append(z[previous] if previous >= 0 else np.zeros_like(z[t]))
            current_controls.append(u[previous] if previous >= 0 else np.zeros_like(u[t]))
            # Preserve the legacy five-target storage strides and four-action
            # torch mean reduction. Only requested state targets are exposed.
            targets.append(z[t:t+horizon])
            future_controls.append(u[t:t+5])
            if decoded:
                grids.append(self._grid(row['shard'])[t:t+horizon])
            ids.append(row['sample_id']); songs.append(row['shard'])
        tensor = lambda rows: torch.from_numpy(np.stack(rows).astype(np.float32, copy=False)).to(device)
        flat_current, flat_targets = tensor(current), tensor(targets)
        initial_control = tensor(current_controls).mean(1)
        future_means = tensor(future_controls)[:, :4].mean(2)
        actions = future_means-torch.cat([initial_control[:, None], future_means[:, :-1]], 1)
        return CoreBatch(PhraseState.from_flat(flat_current),
                         tuple(PhraseState.from_flat(flat_targets[:, h]) for h in range(horizon)),
                         actions[:, :horizon], tuple(ids), tuple(songs),
                         torch.from_numpy(np.stack(grids).astype(np.float32)/127.).to(device)
                         if decoded else None)


def frozen_datasets(config, *, preload_train=False):
    settings = config['data']
    root = Path(settings['cache'])
    complete = read_json(root/'complete.json')
    for split in ('train', 'validation'):
        for filename, key in (('index.json', 'index_sha256'), ('windows.jsonl', 'windows_sha256')):
            if file_sha256(root/split/filename) != complete[split][key]:
                raise ValueError(f'Frozen {split} {filename} hash mismatch')
    train, validation = CoreDataset(root, 'train', preload=preload_train), CoreDataset(root, 'validation')
    indices = validation.continuation_indices
    ids = [validation.windows[i]['sample_id'] for i in indices]
    expected_ids = read_json(settings['validation_ids'])
    if ids != expected_ids:
        raise ValueError('Validation ordered window IDs differ from the frozen continuation cohort')
    if len(train) != settings['training_windows'] or len(indices) != settings['validation_windows']:
        raise ValueError('Frozen training/validation window counts changed')
    if len({validation.windows[i]['shard'] for i in indices}) != settings['validation_songs']:
        raise ValueError('Frozen validation song count changed')
    return train, validation, indices


def data_audit(config):
    train, validation, indices = frozen_datasets(config)
    root = train.root
    paths = [root/'manifest.json', root/'complete.json', Path(config['data']['validation_ids'])]
    paths += [root/split/name for split in ('train', 'validation') for name in ('index.json', 'windows.jsonl')]
    return {'training_windows': len(train),
            'training_zero_prefix_windows': sum(not row['real_prefix'] for row in train.windows),
            'validation_windows': len(indices), 'validation_songs': len({validation.windows[i]['shard'] for i in indices}),
            'validation_indices': indices,
            'validation_ids': [validation.windows[i]['sample_id'] for i in indices],
            'hashes': {str(path): file_sha256(path) for path in paths},
            'codec_sha256': train.manifest['codec_sha256'],
            'extract_sha256': train.manifest['extract_sha256'],
            'action': 'Device torch mean over four segment controls; future phrase mean minus previous phrase mean; zero previous at block starts.',
            'controls_exposed_to_model': False,
            'status': 'validated'}
