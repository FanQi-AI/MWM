"""Content-conditioned local plan corrections from a frozen base model."""
import copy
from dataclasses import replace

import torch
from torch import nn
import torch.nn.functional as F

from .phrase_development import PhraseDevelopment, reference_plan
from .temporal_development import sinusoidal


class LeadLocalPlanner(PhraseDevelopment):
    def __init__(self, base, *, roles=('melody', 'chords'), tracks=6):
        super().__init__(base, 'raw_aligned', roles=roles, tracks=tracks)
        p = base.planner
        self.readout = nn.ModuleDict(dict(
            input=copy.deepcopy(base.executor.core.latent_in),
            transformer=copy.deepcopy(p.transformer),
            norm=copy.deepcopy(p.norm),
            features=copy.deepcopy(p.member_head[:2]),
            output=nn.Linear(base.config.planner_width, len(self.local_indices))))
        self.readout.requires_grad_(True)
        self.readout['transformer'].requires_grad_(False)
        for layer in self.readout['transformer'].layers[-2:]:
            layer.requires_grad_(True)
        nn.init.zeros_(self.readout['output'].weight)
        nn.init.zeros_(self.readout['output'].bias)
        c = base.config.context_phrases
        self.register_buffer('time_encoding', sinusoidal(
            [-(c-i)*8+4 for i in range(c)] + [-7, -5, -3, -1], base.config.planner_width))

    def plan(self, state):
        plan = reference_plan(self.base, state)
        p = self.base.planner
        context = (p.phrase_in(state.planner_latent_history)
                   + p.control_in(state.planner_control_history)
                   + p.context_member_in(state.planner_member_history.flatten(2)))
        observed = self.readout['input'](state.fast_latent_history)
        memory = torch.cat((context, observed), 1) + self.time_encoding[None]
        # Every token is already observed. The mask retains the copied
        # Planner's original chronology while each output reads its segment.
        mask = torch.ones(memory.shape[1], memory.shape[1], device=memory.device, dtype=torch.bool).triu(1)
        hidden = self.readout['transformer'](memory, mask=mask)[:, -4:]
        hidden = self.readout['norm'](hidden) + p.member_queries[None]
        delta = self.readout['output'](self.readout['features'](hidden))
        delta = delta * self.latent_std[self.local_indices]
        update = torch.zeros_like(plan.member_plan).index_add(-1, self.local_indices+8, delta)
        return replace(plan, member_plan=plan.member_plan+update)

    def save(self, path, *, base_checkpoint, base_sha256, extra):
        torch.save(dict(format='lead-local-planner', roles=self.roles,
            tracks=self.tracks, base_checkpoint=str(base_checkpoint), base_sha256=base_sha256,
            readout=self.readout.state_dict(), extra=extra), path)


def load_lead_checkpoint(path, device='cpu'):
    from .hierarchical import load_world_model
    from .structured.data import file_sha256
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if saved.get('format') != 'lead-local-planner':
        raise ValueError('Wrong lead Local checkpoint format')
    if file_sha256(saved['base_checkpoint']) != saved['base_sha256']:
        raise ValueError('Frozen reference hash mismatch')
    base, _ = load_world_model(saved['base_checkpoint'], device=device)
    model = LeadLocalPlanner(base, roles=saved['roles'], tracks=saved['tracks']).to(device)
    model.readout.load_state_dict(saved['readout'], strict=True)
    return model, saved


def highest_pitch_log_probs(activity_logits):
    """Exact highest-active-pitch distribution under Bernoulli note logits.

    Last class is silence. This is an upper-voice proxy, not voice separation.
    No repetition penalty or hand-chosen note is introduced.
    """
    absent = F.logsigmoid(-activity_logits)
    above = absent.flip(-1).cumsum(-1).flip(-1) - absent
    notes = F.logsigmoid(activity_logits) + above
    return torch.cat((notes, absent.sum(-1, keepdim=True)), -1)


def upper_pitch_nll(activity_logits, target_activity):
    pitch = torch.arange(activity_logits.shape[-1], device=activity_logits.device)
    top = torch.where(target_activity.bool(), pitch, -1).amax(-1)
    top = torch.where(top < 0, activity_logits.shape[-1], top)
    return -highest_pitch_log_probs(activity_logits).gather(-1, top[..., None]).mean()


def balanced_note_bce(logits, targets):
    error = F.binary_cross_entropy_with_logits(logits, targets.to(logits.dtype), reduction='none')
    # Independently balance notes and silence within sample/role/channel.
    losses, present = [], []
    for value in (True, False):
        mask = targets.bool() == value
        count = mask.sum((1, 3, 4))
        losses.append((error*mask).sum((1, 3, 4))/count.clamp_min(1))
        present.append(count > 0)
    return (torch.stack(losses).sum(0)/torch.stack(present).sum(0).clamp_min(1)).mean()
