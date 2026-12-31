"""Phrase-level readout of local latent plans with a frozen base model."""
from dataclasses import replace
from contextlib import contextmanager
import torch
from torch import nn

from music_world_model.representations.schema import CANONICAL_TRACKS

@contextmanager
def open_execution(base):
    handle=base.executor.core.token_delta_head.register_forward_hook(lambda module,args,output:torch.zeros_like(output))
    try:yield
    finally:handle.remove()


def reference_plan(base,state):
    plan=base.plan(state);width=base.local_tokens[0]*base.local_tokens[1]
    current=state.fast_latent_history[...,-width:]
    member=torch.cat([plan.member_plan[...,:-width],current+2*(plan.member_plan[...,-width:]-current)],-1)
    return replace(plan,member_plan=member)


class PhraseDevelopment(nn.Module):
    def __init__(self,base,source,*,roles=('melody','chords'),tracks=6):
        super().__init__()
        if source not in ('shared','aligned','raw_aligned'):raise ValueError('Unknown readout source')
        if base.planner_observation!='recent_full' or base.planner.dependent_heads:
            raise ValueError('Requires the audited current-segment observation path')
        if base.executor.core.local_token_mode!='plan_delta_gate':raise ValueError('Expected pinned base model base')
        self.base=base.eval().requires_grad_(False)
        self.source,self.roles,self.tracks=source,tuple(roles),tracks
        token_count,token_dim=base.local_tokens
        if token_count%tracks:raise ValueError('Local track layout must be explicit')
        width=token_count*token_dim;per_track=width//tracks
        # Generic tracks argument only supports the reduced test fixture.
        role_ids=[CANONICAL_TRACKS.index(role) for role in roles]
        if max(role_ids)>=tracks:raise ValueError('Selected role is outside layout')
        offset=base.config.latent_dim-width
        indices=torch.cat([torch.arange(offset+i*per_track,offset+(i+1)*per_track) for i in role_ids])
        self.register_buffer('local_indices',indices)
        self.readout=nn.Linear(base.config.planner_width,len(indices))
        nn.init.zeros_(self.readout.weight);nn.init.zeros_(self.readout.bias)

    @property
    def config(self):return self.base.config
    @property
    def latent_mean(self):return self.base.latent_mean
    @property
    def latent_std(self):return self.base.latent_std
    @property
    def control_std(self):return self.base.control_std
    def observe(self,prefix):return self.base.observe(prefix)
    def normalize_latent(self,z):return self.base.normalize_latent(z)

    def train(self,mode=True):
        super().train(mode);self.base.eval();return self

    def plan(self,state):
        states=[]
        handle=self.base.planner.transformer.register_forward_hook(lambda module,args,output:states.append(output))
        try:plan=reference_plan(self.base,state)
        finally:handle.remove()
        if len(states)!=1:raise RuntimeError('Expected exactly one Planner pass')
        p=self.base.planner;seq=states[0]
        if self.source=='raw_aligned':
            # Follow-up diagnostic: preserve current-segment distinctions before
            # the frozen Planner Transformer. No target or future state input.
            source=p.norm(self.base.executor.core.latent_in(state.fast_latent_history))
        elif self.source=='aligned':
            source=p.norm(seq[:,-4:])
        else:
            source=p.norm(seq[:,-1:]).expand(-1,4,-1)
        features=p.member_head[1](p.member_head[0](source+p.member_queries[None]))
        correction=self.readout(features)*self.latent_std[self.local_indices]
        # Correction is in final absolute plan coordinates, after baseline gain2.
        # No other member fields or plan heads are modified on a fixed state.
        update=torch.zeros_like(plan.member_plan).index_add(-1,self.local_indices+8,correction)
        return replace(plan,member_plan=plan.member_plan+update)

    def step(self,state,*,controls=None,use_bhc=False,plan=None):
        if use_bhc:raise ValueError('This execution mode does not enable BHC')
        plan=self.plan(state) if plan is None else plan
        with open_execution(self.base):
            return self.base.step(state,plan=plan,controls=controls,use_bhc=False)

    def save(self,path,*,base_checkpoint,base_sha256,extra):
        torch.save(dict(format='phrase-development-readout',source=self.source,
            roles=self.roles,tracks=self.tracks,base_checkpoint=str(base_checkpoint),base_sha256=base_sha256,
            readout=self.readout.state_dict(),extra=extra),path)


def load_development_checkpoint(path,device='cpu'):
    import hashlib
    from pathlib import Path
    from .hierarchical import load_world_model
    saved=torch.load(path,map_location='cpu',weights_only=False)
    if saved.get('format')!='phrase-development-readout':raise ValueError('Wrong readout checkpoint format')
    with Path(saved['base_checkpoint']).open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=saved['base_sha256']:
            raise ValueError('Frozen base checkpoint hash mismatch')
    base,base_saved=load_world_model(saved['base_checkpoint'],device=device);del base_saved
    model=PhraseDevelopment(base,saved['source'],roles=saved['roles'],tracks=saved['tracks']).to(device)
    model.readout.load_state_dict(saved['readout'],strict=True)
    return model,saved
