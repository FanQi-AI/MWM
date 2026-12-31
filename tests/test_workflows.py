from dataclasses import replace
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import pytest
import torch
from torch import nn
from music_world_model.world.hierarchical import WorldConfig, HierarchicalWorldModel, load_world_model, save_world_model
from music_world_model.world.midi_guided_planner import MidiGuidedPlanner, load_guided_checkpoint
from music_world_model.workflows.guidance import midi_conditions
from music_world_model.workflows.data import WindowDataset, phrase_windows, sha256, write_json
from music_world_model.workflows.training import loss, guide_loss
from music_world_model.workflows.evaluation import paired_rollout, external_schedule, aggregate
from evaluation.world_model.seven import score_grids, METRICS


def small():
    torch.set_num_threads(2);torch.manual_seed(7)
    config=WorldConfig(latent_dim=24,slow_dim=8,context_phrases=6,planner_width=16,
        planner_depth=1,planner_heads=4,executor_width=16,executor_depth=1,executor_heads=4,
        global_branch_dim=8,adapter_hidden_dim=16,action_conditioned=True)
    world=HierarchicalWorldModel(config).eval()
    batch=dict(context_latents=torch.randn(1,6,4,24),context_controls=torch.rand(1,6,4,8),
               future_latents=torch.randn(1,8,4,24),future_controls=torch.rand(1,8,4,8),
               grids=np.zeros((1,8,4,6,32,128,3),np.float32))
    return world,batch


def state(world,batch):
    return world.observe(dict(latents=batch['context_latents'],controls=batch['context_controls']))


class TinyDecoder(nn.Module):
    def decoder(self,z):
        # Dense symbolic probabilities expose rollout-dependent logits without a full codec.
        return (z.mean(-1).tanh()-5)[:,None,None,None,None].expand(-1,6,32,128,3)


def tracks():
    return [dict(slot=i,role=role,program=0,is_drum=role==3,scope_steps=[0,256],
                 notes=[dict(pitch=60+i,onset_step=4,offset_step=8,velocity=90),
                        dict(pitch=64+i,onset_step=140,offset_step=144,velocity=80)])
            for i,role in enumerate((2,3))]


def test_action_projection_trains_and_changes_plan():
    world,b=small();s=state(world,b)
    a=torch.zeros(1,8);c=a.clone();c[:,1]=.5
    zero=world.plan(s,a);changed=world.plan(s,c)
    for field in ('global_plan','member_plan','slow_plan','horizon_plan'):
        assert not torch.equal(getattr(zero,field),getattr(changed,field))
    weights=dict(global_state=.5,detail_state=1,global_plan=.25,slow_plan=3,member_plan=.25,horizon_plan=.25,member_controls=.25)
    value,_=loss(world,b,weights);value.backward()
    assert world.planner.action_in.weight.grad.abs().sum()>0
    with pytest.raises(ValueError):world.plan(s,torch.zeros(1,7))
    legacy=HierarchicalWorldModel(replace(world.config,action_conditioned=False))
    with pytest.raises(ValueError):legacy.plan(s,a)


def test_action_checkpoint_roundtrip_and_legacy_metadata(tmp_path):
    world,b=small();s=state(world,b);a=torch.ones(1,8)*.1
    path=tmp_path/'new.pt';save_world_model(path,world,codec_checkpoint='unused.pt')
    loaded,_=load_world_model(path);loaded.eval()
    assert torch.equal(world.step(s,action=a)[1].pred_latents,loaded.step(s,action=a)[1].pred_latents)
    legacy=HierarchicalWorldModel(replace(world.config,action_conditioned=False)).eval()
    save_world_model(path,legacy,codec_checkpoint='unused.pt')
    d=torch.load(path,weights_only=False);del d['config']['action_conditioned'];torch.save(d,path)
    loaded,_=load_world_model(path);loaded.eval()
    assert not loaded.planner.action_in.weight.requires_grad
    assert torch.equal(legacy.step(s)[1].pred_latents,loaded.step(s)[1].pred_latents)


def test_direct_midi_branch_all_roles_and_portable_parent(tmp_path):
    world,b=small();model=MidiGuidedPlanner(world,tracks=2,width=16,heads=2,
        local_layout=(4,4),center_guide=True,time_aligned=True).eval()
    s=state(world,b);a=torch.ones(1,8)*.1
    condition=midi_conditions([[]],[tracks()])
    with torch.no_grad():
        base=world.step(s,action=a,use_bhc=True)[1]
        assert torch.equal(base.pred_latents,model.step(s,condition,action=a,use_bhc=True)[1].pred_latents)
    nn.init.normal_(model.branch['output'].weight,0,.03)
    new=model.step(s,condition,action=a,use_bhc=True)[1]
    assert torch.equal(base.planner_output.member_plan[...,:16],new.planner_output.member_plan[...,:16])
    assert not torch.equal(base.pred_latents,new.pred_latents)
    empty=midi_conditions([[]],[[]])
    with torch.no_grad():
        assert torch.equal(base.pred_latents,model.step(s,empty,action=a,use_bhc=True)[1].pred_latents)
    new.pred_latents.square().mean().backward()
    assert model.branch['notes'].pitch.weight.grad.abs().sum()>0
    assert all(p.grad is None for p in world.parameters())
    parent=tmp_path/'parent.pt';save_world_model(parent,world,codec_checkpoint='unused.pt')
    model.save(tmp_path/'guided.pt',parent='parent.pt',parent_sha256=sha256(parent),extra={})
    loaded,_=load_guided_checkpoint(tmp_path/'guided.pt');loaded.eval()
    assert torch.equal(new.pred_latents,loaded.step(s,condition,action=a,use_bhc=True)[1].pred_latents)


def test_multitrack_coverage_expiry_and_input_separation():
    c=midi_conditions([[]],[tracks()],phrase=1)
    assert set(c['guide']['categorical'][0,:,3].tolist())=={0,1}
    assert (c['guide']['categorical'][...,2]==0).sum()==2
    expired=midi_conditions([[]],[tracks()],phrase=2)
    assert (expired['guide']['categorical'][...,2]==2).all()
    invalid=tracks();invalid[1]['slot']=0
    with pytest.raises(ValueError):midi_conditions([[]],[invalid])


def test_tt_slow_only_private_history_and_64bar():
    world,b=small();world.codec=TinyDecoder()
    actions,controls=external_schedule(b)
    records,states=paired_rollout(world,b,actions=actions,controls=controls,horizon=8)
    assert len(records)==24 and sum(r['terminal'] for r in records)==3
    assert states['TT'].fast_latent_history.data_ptr()!=states['PP'].fast_latent_history.data_ptr()
    changed=deepcopy(b);changed['future_latents'][:,:,:,:8]+=10
    again,other=paired_rollout(world,changed,actions=actions,controls=controls,horizon=8)
    assert torch.equal(states['PP'].fast_latent_history,other['PP'].fast_latent_history)
    assert torch.equal(states['BHC'].fast_latent_history,other['BHC'].fast_latent_history)
    assert not torch.equal(states['TT'].fast_latent_history,other['TT'].fast_latent_history)
    changed=deepcopy(b);changed['future_latents'][:,:,:,8:]+=50
    _,other=paired_rollout(world,changed,actions=actions,controls=controls,horizon=8)
    assert torch.equal(states['TT'].fast_latent_history,other['TT'].fast_latent_history)
    s=state(world,b);p=world.plan(s,actions[:,0])
    _,out=world.step(s,plan=p,controls=controls[:,0],teacher_slow=b['future_latents'][:,0,:,:8])
    assert out.planner_output is p
    with pytest.raises(ValueError):world.step(s,plan=p,use_bhc=True,teacher_slow=b['future_latents'][:,0,:,:8])


def test_seven_metrics_sc_gc_carry_in_and_silence():
    g=np.zeros((6,128,128,3),np.float32)
    for bar in range(8):
        for offset,pitch in [(0,60),(4,64),(8,67)]:g[0,bar*16+offset,pitch,:]=1
    m=score_grids(g,g)['scalars']
    assert set(METRICS)<=set(m)
    assert m['sc']==pytest.approx(1) and m['gc']==pytest.approx(1)
    assert all(m[k]==pytest.approx(0) for k in METRICS if k not in ['sc','gc'])
    m=score_grids(np.zeros_like(g),g)['scalars'];assert m['sc']==0 and m['gc']==0
    silent=score_grids(np.zeros_like(g),np.zeros_like(g))['scalars'];assert silent['sc'] is None
    carry=np.zeros_like(g);carry[0,:4,60,1]=1
    diagnostics=score_grids(carry,carry)['sc_gc_diagnostics']
    assert diagnostics['pitched_event_count']==1 and diagnostics['gc_kappa']==0


def test_exact_frozen_cohorts():
    root=Path(__file__).resolve().parents[1]
    for name,windows,songs in [('test_32bar',1024,102),('test_64bar',396,44),('test_native8',102,102),('train',9847,1160)]:
        m=json.loads((root/'manifests'/f'{name}.json').read_text())
        assert len(m['windows'])==windows and len({r['song_id'] for r in m['windows']})==songs
    index=json.loads((root/'manifests/test_phrases.json').read_text())['phrases']
    for h in [4,8]:
        m=json.loads((root/f'manifests/test_{h*8}bar.json').read_text())
        assert phrase_windows(index,h)==m['windows']


def test_equal_song_aggregation_and_paired_contrast():
    rows=[]
    for song,n,value in [('a',1,.2),('b',3,.8)]:
        for w in range(n):
            for path,shift in [('PP',0),('BHC',.1)]:
                rows.append(dict(song_id=song,sample_id=f'{song}{w}',setting='fixed',path=path,terminal=True,metrics=dict(activity_f1=value+shift)))
    report=aggregate(rows,resamples=100,seed=1)
    assert report['scores']['PP']['activity_f1']['mean']==pytest.approx(.5)
    assert report['paired_contrasts']['BHC_minus_PP']['activity_f1']['mean']==pytest.approx(.1)


def test_guide_training_reaches_attention_after_output_warmup():
    world,b=small();world.codec=TinyDecoder()
    model=MidiGuidedPlanner(world,tracks=2,width=16,heads=2,local_layout=(4,4),center_guide=True,time_aligned=True)
    nn.init.normal_(model.branch['output'].weight,0,.03)
    c=midi_conditions([[]],[tracks()]);weights=dict(plan=1,state=.5,notes=.1,guide=.1,background=5)
    value,_=guide_loss(model,b,c,[tracks()],weights);value.backward()
    assert model.branch['guide_attention'].in_proj_weight.grad.abs().sum()>0
    assert all(p.grad is None for p in world.parameters())


def test_reader_full_horizon_padding_and_discontinuity(tmp_path):
    (tmp_path/'test').mkdir()
    z=np.zeros((14,4,24),np.float32);u=np.zeros((14,4,8),np.float32)
    np.savez(tmp_path/'test/song.npz',latents=z,controls=u,start_bars=np.arange(14)*8)
    write_json(tmp_path/'manifest.json',dict(codec_sha256='test-codec'))
    row=dict(sample_id='song::48',song_id='song',split='test',shard='song.npz',
             context_bars=list(range(0,48,8)),target_bars=list(range(48,112,8)))
    manifest=dict(split='test',song_count=1,window_count=1,windows=[row])
    ds=WindowDataset(tmp_path,manifest,expected_split='test',codec_sha256='test-codec')
    assert ds.batch([0],horizon=8)['future_latents'].shape==(1,8,4,24)
    with pytest.raises(ValueError):WindowDataset(tmp_path,manifest,expected_split='train')
    with pytest.raises(ValueError):WindowDataset(tmp_path,manifest,codec_sha256='other-codec')
    row['context_bars']=[40];row['target_bars']=[48];manifest['prefix_padding']='left_zero'
    ds=WindowDataset(tmp_path,manifest)
    assert ds.batch([0],horizon=1)['context_latents'].shape==(1,6,4,24)
    row['context_bars']=[32];ds=WindowDataset(tmp_path,manifest)
    with pytest.raises(ValueError):ds.batch([0],horizon=1)


def test_public_score_checks_shared_references(tmp_path):
    from types import SimpleNamespace
    from music_world_model.workflows.cli import score
    grid=np.zeros((4,6,32,128,3),np.float32)
    grid[:,0,::4,60,:]=1
    np.savez(tmp_path/'a.npz',prediction=grid,reference=grid)
    write_json(tmp_path/'cohort.json',dict(split='test',horizon_phrases=1,
        windows=[dict(sample_id='song::0',song_id='song')]))
    write_json(tmp_path/'predictions.json',[dict(method='A',sample_id='song::0',file='a.npz')])
    write_json(tmp_path/'config.json',dict(bootstrap_resamples=10,bootstrap_seed=0))
    args=SimpleNamespace(predictions=tmp_path/'predictions.json',manifest=tmp_path/'cohort.json',
                         config=tmp_path/'config.json',output=tmp_path/'result')
    score(args)
    report=json.loads((tmp_path/'result/summary.json').read_text())
    assert report['scores']['A']['sc']['mean']==pytest.approx(1)
    assert report['scores']['A']['gc']['mean']==pytest.approx(1)
    np.savez(tmp_path/'b.npz',prediction=grid,reference=np.zeros_like(grid))
    write_json(tmp_path/'predictions.json',[dict(method='A',sample_id='song::0',file='a.npz'),
        dict(method='B',sample_id='song::0',file='b.npz')])
    args.output=tmp_path/'invalid'
    with pytest.raises(ValueError,match='identical aligned reference'):score(args)
