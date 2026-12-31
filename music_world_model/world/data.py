from pathlib import Path
import numpy as np
import torch
from ..dataset.phrase_sequence_dataset import PhraseSequenceDataset
from ..plans import StructuredPlanState
from .state import MWMState
from .world_model import phrase_controls, append_history


class WorldSequenceDataset(torch.utils.data.Dataset):
    """Contiguous prefix + future phrases; future stays outside deployment state."""
    def __init__(self, root, split, phrases=2, context_len=6, latent_root=None):
        self.root, self.split, self.phrases = Path(root), split, phrases
        self.latent_root = None if latent_root is None else Path(latent_root)
        if phrases < 1:
            raise ValueError('phrases must be positive')
        self.base = PhraseSequenceDataset(str(root), split, context_len=context_len,
                                         rollout_horizon=phrases + 3, target_key='phrase_global_mean')

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        raw = self.base.samples[i]
        payloads = [np.load(self.root / self.split / row['relative_path'], allow_pickle=True).item()
                    for row in raw['context'] + raw['future']]
        n = len(raw['context'])
        z = torch.from_numpy(np.stack([p['member_latents'] for p in payloads]).astype(np.float32))
        u = torch.from_numpy(np.stack([p['member_controls'] for p in payloads]).astype(np.float32))
        result = {'context_latents': z[:n], 'context_controls': u[:n], 'future_latents': z[n:],
                'future_controls': u[n:], 'sample_id': f"{raw['song_id']}::{raw['target']['phrase_start_bar']}"}
        if self.latent_root is not None:
            result['future_segments'] = torch.from_numpy(np.stack([
                np.stack([np.load(self.latent_root / self.split / rel, allow_pickle=True).item()['segment_tensor']
                          for rel in p['segment_relative_paths']])
                for p in payloads[n:n + self.phrases]]).astype(np.float32))
        return result


def prefix_state(batch, slow_dim=32):
    z, u = batch['context_latents'], batch['context_controls']
    b, p = z.shape[:2]
    slow = z[..., :slow_dim].mean(2)
    # Prefix slow uses observed phrase-global means, with no future lookup.
    s = slow[:, -1:, :].expand(-1, 4, -1)
    return MWMState(z[:, -1], u[:, -1], s, s, slow,
                    phrase_controls(u.flatten(0, 1)).reshape(b, p, 9), u).validate()


def teacher_plan(batch, index, slow_dim=32):
    z = batch['future_latents'][:, index:index + 4]
    u = batch['future_controls'][:, index:index + 4]
    b, h = z.shape[:2]
    slow = z[..., :slow_dim].mean(2)
    ctl = phrase_controls(u.flatten(0, 1)).reshape(b, h, 9)
    return StructuredPlanState(torch.cat([slow[:, 0], ctl[:, 0]], -1),
                               torch.cat([u[:, 0], z[:, 0]], -1),
                               torch.cat([ctl, slow], -1), slow[:, 0])


def observed_action(batch, index):
    previous = batch['context_controls'][:, -1] if index == 0 else batch['future_controls'][:, index - 1]
    return batch['future_controls'][:, index].mean(1) - previous.mean(1)


def teacher_next_state(state, batch, index, slow_dim=32):
    z, u = batch['future_latents'][:, index], batch['future_controls'][:, index]
    slow = z[..., :slow_dim].mean(1)
    s = slow[:, None].expand(-1, 4, -1)
    return MWMState(append_history(state.fast_latent_history, z), append_history(state.control_history, u),
                    append_history(state.pre_adapter_slow_history, s), append_history(state.adapted_slow_history, s),
                    append_history(state.planner_latent_history, slow[:, None]),
                    append_history(state.planner_control_history, phrase_controls(u)[:, None]),
                    append_history(state.planner_member_history, u[:, None]))
