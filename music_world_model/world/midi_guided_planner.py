"""MIDI event attention for local member-plan updates over a frozen predictor."""
from dataclasses import replace
from pathlib import Path
from .hierarchical import HierarchicalWorldModel, load_world_model
import math
import torch
from torch import nn
from .lead_local_planner import load_lead_checkpoint
from .structured.data import file_sha256


class NoteEncoder(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.pitch=nn.Embedding(129,width);self.program=nn.Embedding(129,width)
        self.kind=nn.Embedding(3,width);self.slot=nn.Embedding(65,width)
        self.features=nn.Sequential(nn.Linear(19,width),nn.SiLU(),nn.Linear(width,width))
        self.norm=nn.LayerNorm(width)
    def forward(self,notes):
        cat,f=notes['categorical'],notes['continuous']
        phase=f[...,:2,None]*f.new_tensor([1.,2.,4.])*math.pi
        features=torch.cat((f,phase.sin().flatten(-2),phase.cos().flatten(-2)),-1)
        return self.norm(self.pitch(cat[...,0])+self.program(cat[...,1])+self.kind(cat[...,2])+self.slot(cat[...,3])+self.features(features))


def guide_time_mask(notes, *, tracks, local_steps, heads):
    """Only overlapping note events plus coverage/null tokens are visible locally.

    Events use phrase-relative time; flattening is member, role, local time.
    Coverage/null tokens keep every query valid, including rests/unknown regions.
    """
    cat, f = notes['categorical'], notes['continuous']
    t = (torch.arange(4,device=f.device)[:,None,None]/4
         + torch.arange(local_steps,device=f.device)[None,None,:]/(4*local_steps))
    start = t.expand(4,tracks,local_steps).flatten()
    end = start+1/(4*local_steps)
    overlap = (f[:,None,:,0] < end[None,:,None]) & ((f[:,:,0]+f[:,:,1])[:,None,:] > start[None,:,None])
    visible = (cat[:,None,:,2] != 0) | overlap
    visible = visible & ~notes['padding_mask'][:,None,:]
    if not visible.any(-1).all():
        raise ValueError('A guide requires a coverage or null token for every time query')
    return (~visible).repeat_interleave(heads,dim=0)


class MidiGuidedPlanner(nn.Module):
    def __init__(self,base,*,tracks=6,width=128,heads=4,center_guide=False,time_aligned=False,local_layout=None):
        super().__init__();self.base=base.eval().requires_grad_(False)
        self.tracks,self.width,self.heads=tracks,width,heads
        self.center_guide,self.time_aligned=center_guide,time_aligned
        self.parent_kind = 'action_conditioned' if isinstance(base, HierarchicalWorldModel) else 'lead_local'
        if self.parent_kind == 'action_conditioned':
            if not base.config.action_conditioned:
                raise ValueError('The branch requires an action-conditioned parent')
            layout = local_layout or base.local_tokens or (48, 192)
        else:
            layout = base.base.local_tokens
        self.local_layout = tuple(layout)
        if len(layout) != 2 or min(layout) < 1 or layout[0] % tracks:
            raise ValueError('Local layout must contain a whole number of tokens per role')
        self.local_width = layout[0] * layout[1]
        if self.local_width > base.config.latent_dim - base.config.slow_dim:
            raise ValueError('Local layout overlaps the global state')
        self.offset=base.config.latent_dim-self.local_width;self.per_role=self.local_width//tracks
        self.local_steps=layout[0]//tracks
        unit=layout[1] if time_aligned else self.per_role
        self.branch=nn.ModuleDict(dict(notes=NoteEncoder(width),query=nn.Linear(base.config.planner_width,width),
            roles=nn.Embedding(tracks,width),members=nn.Embedding(4,width),
            local=nn.Linear(unit,width),history_attention=nn.MultiheadAttention(width,heads,batch_first=True,dropout=0.),
            guide_attention=nn.MultiheadAttention(width,heads,batch_first=True,dropout=0.),
            norm=nn.LayerNorm(width),hidden=nn.Sequential(nn.Linear(width,width),nn.SiLU()),output=nn.Linear(width,unit)))
        if time_aligned:self.branch['times']=nn.Embedding(self.local_steps,width)
        nn.init.zeros_(self.branch['output'].weight);nn.init.zeros_(self.branch['output'].bias)
    @property
    def config(self):return self.base.config
    @property
    def latent_std(self):return self.base.latent_std
    def observe(self,history):return self.base.observe(dict(latents=history['latents'],controls=history.get('observed_controls', history.get('controls'))))
    def train(self,mode=True):
        super().train(mode);self.base.eval();return self
    def plan(self,state,condition=None,*,action=None,enabled=True):
        if self.parent_kind == 'action_conditioned':
            plan = self.base.plan(state, action=action)
            features = [plan.shared_memory[:, None].expand(-1, 4, -1)]
        else:
            if action is not None:
                raise ValueError('Legacy guide parent has no descriptor-action interface')
            features=[]
            hook=self.base.readout['features'].register_forward_hook(lambda m,args,out:features.append(out))
            try:plan=self.base.plan(state)
            finally:hook.remove()
            if len(features)!=1:raise RuntimeError('Expected frozen planner features once')
        if not enabled or condition is None:
            return plan
        b=len(features[0]);local=plan.member_plan[...,self.offset+8:]/self.latent_std[self.offset:]
        query=self.branch['query'](features[0])[:,:,None]+self.branch['roles'].weight[None,None]+self.branch['members'].weight[None,:,None]
        if self.time_aligned:
            query=query[:,:,:,None]+self.branch['times'].weight[None,None,None]
            query=query+self.branch['local'](local.reshape(b,4,self.tracks,self.local_steps,-1))
            query=query.flatten(1,3)
        else:
            query=query+self.branch['local'](local.reshape(b,4,self.tracks,self.per_role));query=query.flatten(1,2)
        history=self.branch['notes'](condition['history']);guide=self.branch['notes'](condition['guide'])
        hist,_=self.branch['history_attention'](query,history,history,key_padding_mask=condition['history']['padding_mask'],need_weights=False)
        mask=guide_time_mask(condition['guide'],tracks=self.tracks,local_steps=self.local_steps,heads=self.heads) if self.time_aligned else None
        guided,_=self.branch['guide_attention'](query,guide,guide,key_padding_mask=condition['guide']['padding_mask'],attn_mask=mask,need_weights=False)
        hidden=self.branch['norm'](query+hist+guided)
        delta=self.branch['output'](self.branch['hidden'](hidden))
        if self.center_guide:
            cat=torch.tensor([128,128,2,64],device=query.device).expand(b,1,4)
            null=self.branch['notes'](dict(categorical=cat,continuous=query.new_zeros(b,1,7)))
            absent,_=self.branch['guide_attention'](query,null,null,need_weights=False)
            correction=self.branch['output'](self.branch['hidden'](self.branch['norm'](query+hist+absent)))
            available=((condition['guide']['categorical'][...,2]==1)&~condition['guide']['padding_mask']).any(-1)
            delta=torch.where(available[:,None,None],delta-correction,torch.zeros_like(delta))
        delta=delta.reshape(b,4,self.local_width)*self.latent_std[self.offset:]
        member=torch.cat((plan.member_plan[...,:self.offset+8],plan.member_plan[...,self.offset+8:]+delta),-1)
        return replace(plan,member_plan=member)
    def step(self,state,condition=None,*,enabled=True,action=None,controls=None,use_bhc=False,teacher_slow=None):
        plan = self.plan(state, condition, action=action, enabled=enabled)
        if self.parent_kind == 'action_conditioned':
            return self.base.step(state, plan=plan, controls=controls, use_bhc=use_bhc,
                                  teacher_slow=teacher_slow)
        if controls is not None or use_bhc or teacher_slow is not None:
            raise ValueError('Legacy guide parents do not implement the BHC/control paths')
        return self.base.step(state,plan=plan)
    def save(self,path,*,parent,parent_sha256,extra):
        torch.save(dict(format='midi-guided-planner',parent=str(parent),parent_sha256=parent_sha256,
            parent_kind=self.parent_kind,local_layout=self.local_layout,
            tracks=self.tracks,width=self.width,heads=self.heads,center_guide=self.center_guide,time_aligned=self.time_aligned,
            branch=self.branch.state_dict(),extra=extra),path)


def load_guided_checkpoint(path,device='cpu',*,with_codec=False,codec_checkpoint=None):
    saved=torch.load(path,map_location='cpu',weights_only=False)
    if saved.get('format')!='midi-guided-planner':raise ValueError('Wrong MIDI guide checkpoint')
    parent = Path(saved['parent'])
    if not parent.is_absolute() and (Path(path).parent/parent).is_file():
        parent = Path(path).parent/parent
    if file_sha256(parent)!=saved['parent_sha256']:raise ValueError('Frozen parent changed')
    if saved.get('parent_kind') == 'action_conditioned':
        base,_=load_world_model(parent,device,with_codec=with_codec,codec_checkpoint=codec_checkpoint)
    else:
        base,_=load_lead_checkpoint(parent,device)
    model=MidiGuidedPlanner(base,tracks=saved['tracks'],width=saved['width'],heads=saved['heads'],
        center_guide=saved.get('center_guide',False),time_aligned=saved.get('time_aligned',False),
        local_layout=saved.get('local_layout')).to(device)
    model.branch.load_state_dict(saved['branch'],strict=True)
    return model,saved
