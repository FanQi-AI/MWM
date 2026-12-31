"""Local plan corrections using time-aligned latent queries."""
from dataclasses import replace
import math

import torch
from torch import nn
import torch.nn.functional as F

from .phrase_development import PhraseDevelopment, reference_plan


def sinusoidal(positions, width):
    frequency = torch.exp(torch.arange(0, width, 2) * (-math.log(10000.) / width))
    phase = torch.as_tensor(positions)[:, None] * frequency
    return torch.stack((phase.sin(), phase.cos()), -1).flatten(1)


class TemporalDevelopment(PhraseDevelopment):
    def __init__(self, base, timing, *, width=128, roles=('melody', 'chords'), tracks=6):
        super().__init__(base, 'raw_aligned', roles=roles, tracks=tracks)
        if timing not in ('unordered', 'ordered') or width % 4:
            raise ValueError('Expected unordered/ordered timing and width divisible by four')
        self.timing, self.width = timing, width
        # Replace the previous frozen-feature linear readout with one small,
        # trainable attention layer. All four factorial arms share this module.
        self.readout = nn.ModuleDict({
            'input': nn.Linear(base.config.planner_width, width),
            'query': nn.Linear(base.config.planner_width, width),
            'attention': nn.TransformerDecoderLayer(width, 4, width * 4, dropout=0.,
                activation='gelu', batch_first=True, norm_first=True),
            'norm': nn.LayerNorm(width),
            'output': nn.Linear(width, len(self.local_indices)),
        })
        nn.init.zeros_(self.readout['output'].weight)
        nn.init.zeros_(self.readout['output'].bias)
        c = base.config.context_phrases
        # Times are bar centres relative to the next phrase boundary, and
        # depend exclusively on observed slots, never on target song metadata.
        positions = [-(c-i)*8+4 for i in range(c)] + [-7, -5, -3, -1]
        self.register_buffer('time_encoding', sinusoidal(positions, width))

    def memory(self, state):
        p = self.base.planner
        history = (p.phrase_in(state.planner_latent_history)
                   + p.control_in(state.planner_control_history)
                   + p.context_member_in(state.planner_member_history.flatten(2)))
        current = self.base.executor.core.latent_in(state.fast_latent_history)
        return torch.cat((history, current), 1)

    def correction(self, memory):
        memory = self.readout['input'](memory)
        if self.timing == 'ordered':
            memory = memory + self.time_encoding.to(memory.dtype)[None]
        query = self.readout['query'](self.base.planner.member_queries)[None]
        query = query.expand(len(memory), -1, -1)
        hidden = self.readout['attention'](query, memory)
        return self.readout['output'](self.readout['norm'](hidden))

    def plan(self, state):
        plan = reference_plan(self.base, state)
        correction = self.correction(self.memory(state)) * self.latent_std[self.local_indices]
        update = torch.zeros_like(plan.member_plan).index_add(-1, self.local_indices + 8, correction)
        return replace(plan, member_plan=plan.member_plan + update)

    def save(self, path, *, base_checkpoint, base_sha256, extra):
        torch.save(dict(format='temporal-development', timing=self.timing,
            width=self.width, roles=self.roles, tracks=self.tracks,
            base_checkpoint=str(base_checkpoint), base_sha256=base_sha256,
            readout=self.readout.state_dict(), extra=extra), path)


def load_temporal_checkpoint(path, device='cpu'):
    from .hierarchical import load_world_model
    from .structured.data import file_sha256
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if saved.get('format') != 'temporal-development':
        raise ValueError('Wrong temporal checkpoint format')
    if file_sha256(saved['base_checkpoint']) != saved['base_sha256']:
        raise ValueError('Frozen base hash mismatch')
    base, _ = load_world_model(saved['base_checkpoint'], device=device)
    model = TemporalDevelopment(base, saved['timing'], width=saved['width'],
        roles=saved['roles'], tracks=saved['tracks']).to(device)
    model.readout.load_state_dict(saved['readout'], strict=True)
    return model, saved


def balanced_change_bce(logits, target, previous):
    """Mean BCE over present retain-note/add/delete/retain-silence groups.

    Arrays are [batch, segment, role, time, pitch, onset/activity]. Balance
    within each sample/role/channel, then average those units. Real preceding
    and target grids define supervision only; they are never model inputs.
    Empty groups are omitted. Perfectly repeated GT explicitly teaches keep.
    """
    if logits.shape != target.shape or target.shape != previous.shape or logits.ndim != 6:
        raise ValueError('Expected matching [B,S,R,T,P,C] arrays')
    target, previous = target.bool(), previous.bool()
    error = F.binary_cross_entropy_with_logits(logits, target.to(logits.dtype), reduction='none')
    terms, present = [], []
    for before, after in ((True, True), (False, True), (True, False), (False, False)):
        mask = (previous == before) & (target == after)
        count = mask.sum((1, 3, 4))
        terms.append((error * mask).sum((1, 3, 4)) / count.clamp_min(1))
        present.append(count > 0)
    return (torch.stack(terms).sum(0) / torch.stack(present).sum(0).clamp_min(1)).mean()


def grid_events(grid):
    """Cached uint8 grid -> boolean onset/activity, matching official evaluator."""
    onset = grid[..., 0] > 63.5
    return torch.stack((onset, onset | (grid[..., 1] > 63.5)), -1)


def decoded_change_loss(codec, outputs, b, role_ids=(0, 2)):
    previous = grid_events(torch.as_tensor(b['current_grids'], device=outputs[0].pred_latents.device))
    terms = []
    for h, output in enumerate(outputs):
        z = output.pred_latents
        logits = codec.decoder(z.flatten(0, 1)).reshape(len(z), 4, 6, 32, 128, 3)
        # max of logits has exactly the evaluator's onset OR sustain threshold.
        logits = torch.stack((logits[..., 0], torch.maximum(logits[..., 0], logits[..., 1])), -1)
        target = grid_events(torch.as_tensor(b['grids'][:, h], device=z.device))
        terms.append(balanced_change_bce(logits[:, :, role_ids], target[:, :, role_ids],
                                        previous[:, :, role_ids]))
        previous = target
    return torch.stack(terms).mean()
