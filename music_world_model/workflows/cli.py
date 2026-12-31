"""Run with python -m music_world_model.workflows.cli --help."""
import argparse
from dataclasses import asdict
from pathlib import Path
import json
import os
import shutil
import numpy as np
import torch
from .data import WindowDataset, read_json, write_json, sha256
from .training import loss, guide_loss
from .guidance import midi_conditions
from .evaluation import paired_rollout, external_schedule, aggregate
from music_world_model.world.hierarchical import WorldConfig, HierarchicalWorldModel, save_world_model, load_world_model
from music_world_model.world.midi_guided_planner import MidiGuidedPlanner, load_guided_checkpoint
from music_world_model.checkpoint import load_symbolic_codec
from music_world_model.correction.bhc import BoundaryHistoryCorrection


def configure(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')


def new_output(path):
    p = Path(path)
    if p.exists() and any(p.iterdir()):
        raise ValueError('Output must be empty; existing checkpoints and records are retained')
    p.mkdir(parents=True,exist_ok=True)
    return p


def portable_copy(source, destination):
    if Path(source).resolve() != Path(destination).resolve():
        shutil.copy2(source,destination)
    return Path(destination)


def train(args):
    config = read_json(args.config)
    settings = config['training']
    configure(settings['seed'])
    output = new_output(args.output)
    codec_hash = sha256(args.codec)
    dataset = WindowDataset(args.cache,args.manifest,expected_split='train',codec_sha256=codec_hash)
    world = HierarchicalWorldModel(WorldConfig(**config['model'])).to(args.device)
    if not world.config.action_conditioned:
        raise ValueError('Training must enable action_conditioned')
    statistics = read_json(args.statistics)
    if statistics.get('split') != 'train' or statistics.get('codec_sha256') != codec_hash:
        raise ValueError('Statistics must be derived from the matching training cache')
    world.set_statistics(statistics)
    optimizer = torch.optim.AdamW([p for p in world.parameters() if p.requires_grad],
                                 lr=settings['lr'],weight_decay=settings['weight_decay'])
    rng = np.random.default_rng(settings['seed'])
    batch_size,microbatch = settings['effective_batch'],settings['microbatch']
    if len(dataset) < batch_size or batch_size % microbatch:
        raise ValueError('Distinct-window batch and exact accumulation are required')
    provenance = dict(config=config,codec_sha256=codec_hash,manifest_sha256=sha256(args.manifest),
                      statistics_sha256=sha256(args.statistics),artifact_scope='action_conditioned',
                      initialization='fresh',training_split='train')
    write_json(output/'run.json',provenance)
    seen=set()
    world.train()
    with (output/'training.jsonl').open('w') as stream:
        for step in range(1,settings['updates']+1):
            indices = rng.choice(len(dataset),batch_size,replace=False)
            seen.update(map(int,indices))
            optimizer.zero_grad(set_to_none=True)
            total = 0.
            for start in range(0,batch_size,microbatch):
                b = dataset.batch(indices[start:start+microbatch],horizon=4,device=args.device,
                                  context=world.config.context_phrases)
                value,terms = loss(world,b,settings['objective_weights'])
                if not torch.isfinite(value):
                    raise FloatingPointError('Nonfinite training objective')
                (value*microbatch/batch_size).backward()
                total += float(value.detach())*microbatch/batch_size
            norm=torch.nn.utils.clip_grad_norm_(world.parameters(),settings['clip'],error_if_nonfinite=True)
            optimizer.step()
            stream.write(json.dumps(dict(update=step,loss=total,gradient_norm=float(norm)))+'\n')
            if step == 1 or step % 100 == 0:
                print(f'update {step}/{settings["updates"]}: {total:.6f}',flush=True)
    codec = portable_copy(args.codec,output/'codec.pt')
    save_world_model(output/'model.pt',world,codec_checkpoint=codec,optimizer=optimizer,
                  extra={**provenance,'updates':settings['updates'],'unique_windows_seen':len(seen)})
    # Relative binding plus the hash makes the checkpoint directory relocatable.
    saved=torch.load(output/'model.pt',weights_only=False,map_location='cpu')
    saved['codec_checkpoint']='codec.pt'
    torch.save(saved,output/'model.pt')
    write_json(output/'completion.json',dict(updates=settings['updates'],unique_windows_seen=len(seen),
                                           checkpoint_sha256=sha256(output/'model.pt')))


def statistics(args):
    dataset = WindowDataset(args.cache,args.manifest,expected_split='train')
    accum={}
    for name in sorted({r['shard'] for r in dataset.rows}):
        arrays=dataset.arrays(name)
        for key,field in [('latent','latents'),('control','controls')]:
            x=arrays[field].reshape(-1,arrays[field].shape[-1]).astype(np.float64)
            count,mean,m2=accum.get(key,(0,np.zeros(x.shape[-1]),np.zeros(x.shape[-1])))
            delta=x.mean(0)-mean;n=len(x);new=count+n
            accum[key]=(new,mean+delta*n/new,m2+((x-x.mean(0))**2).sum(0)+delta**2*count*n/new)
    result=dict(split='train',codec_sha256=dataset.metadata['codec_sha256'],manifest_sha256=sha256(args.manifest))
    for key,(n,mean,m2) in accum.items():
        result[key+'_mean']=mean.tolist();result[key+'_std']=np.maximum(np.sqrt(m2/n),1e-4).tolist()
    write_json(args.output,result)


def train_guide(args):
    config=read_json(args.config);settings=config['training'];configure(settings['seed'])
    output=new_output(args.output)
    base,saved=load_world_model(args.parent,args.device,with_codec=True,codec_checkpoint=args.codec)
    dataset=WindowDataset(args.cache,args.manifest,expected_split='train',codec_sha256=saved['codec_sha256'])
    examples=[json.loads(x) for x in Path(args.examples).read_text().splitlines() if x.strip()]
    lookup={r['sample_id']:i for i,r in enumerate(dataset.rows)}
    if not examples or any(e['sample_id'] not in lookup for e in examples):
        raise ValueError('Every guide example must reference a training window')
    if len(examples)<settings['batch_size']:
        raise ValueError('Not enough guide examples for a distinct-window batch')
    model=MidiGuidedPlanner(base,**config['branch']).to(args.device).train()
    optimizer=torch.optim.AdamW(model.branch.parameters(),lr=settings['lr'],weight_decay=settings['weight_decay'])
    rng=np.random.default_rng(settings['seed'])
    with (output/'training.jsonl').open('w') as stream:
        for step in range(1,settings['updates']+1):
            selected=[examples[i] for i in rng.choice(len(examples),settings['batch_size'],replace=False)]
            b=dataset.batch([lookup[e['sample_id']] for e in selected],horizon=1,device=args.device,decoded=True)
            c=midi_conditions([e['history_tracks'] for e in selected],[e['guide_tracks'] for e in selected],args.device)
            optimizer.zero_grad(set_to_none=True)
            value,terms=guide_loss(model,b,c,[e['guide_tracks'] for e in selected],settings['objective_weights'])
            if not torch.isfinite(value):raise FloatingPointError('Nonfinite guide objective')
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.branch.parameters(),settings['clip'],error_if_nonfinite=True)
            optimizer.step()
            stream.write(json.dumps(dict(update=step,loss=float(value.detach())))+'\n')
    # Bundle an independently resolvable parent and its matched codec.
    parent=portable_copy(args.parent,output/'parent.pt')
    codec_source=Path(args.codec) if args.codec else Path(args.parent).parent/saved['codec_checkpoint']
    portable_copy(codec_source,output/'codec.pt')
    saved['codec_checkpoint']='codec.pt';torch.save(saved,parent)
    model.save(output/'guided.pt',parent='parent.pt',parent_sha256=sha256(parent),
               extra=dict(config=config,examples_sha256=sha256(args.examples),parent_source_sha256=sha256(args.parent)))
    write_json(output/'run.json',dict(config=config,examples_sha256=sha256(args.examples),
                                    checkpoint_sha256=sha256(output/'guided.pt')))


def evaluate(args):
    config=read_json(args.config);configure(config['bootstrap_seed'])
    output=new_output(args.output)
    model,saved=load_world_model(args.checkpoint,args.device,with_codec=True,codec_checkpoint=args.codec)
    model.bhc=BoundaryHistoryCorrection(**config['bhc']).to(args.device)
    dataset=WindowDataset(args.cache,args.manifest,expected_split='test',codec_sha256=saved['codec_sha256'])
    horizon=dataset.manifest['horizon_phrases']
    if args.mode=='long' and horizon not in (4,8):
        raise ValueError('Long rollout requires the 32- or 64-bar manifest')
    if args.mode=='native' and horizon!=1:
        raise ValueError('Native comparison requires the eight-bar manifest')
    schedules=read_json(args.schedule) if args.schedule else None
    if args.mode=='native' and schedules is not None:
        raise ValueError('Native comparison uses zero actions and predicted controls')
    records=[]
    for i,row in enumerate(dataset.rows):
        b=dataset.batch([i],horizon=horizon,device=args.device,decoded=True)
        if args.mode=='native':
            actions=b['future_controls'].new_zeros(1,horizon,8);controls=None;paths=('PP','BHC')
        else:
            paths=('TT','PP','BHC')
            if schedules is None:
                actions,controls=external_schedule(b)
            else:
                schedule=schedules[row['sample_id']]
                actions=torch.tensor(schedule['actions'],dtype=torch.float32,device=args.device)[None]
                controls=torch.tensor(schedule['controls'],dtype=torch.float32,device=args.device)[None]
        rows,_=paired_rollout(model,b,actions=actions,controls=controls,horizon=horizon,paths=paths)
        for r in rows:
            r.update(sample_id=row['sample_id'],song_id=row['song_id'],setting='fixed')
        records.extend(rows)
        if (i+1)%10==0:print(f'{i+1}/{len(dataset)} windows',flush=True)
    write_json(output/'records.json',records)
    write_json(output/'summary.json',aggregate(records,resamples=config['bootstrap_resamples'],seed=config['bootstrap_seed']))
    write_json(output/'run.json',dict(config=config,mode=args.mode,horizon_bars=horizon*8,
               checkpoint_sha256=sha256(args.checkpoint),codec_sha256=saved['codec_sha256'],
               manifest_sha256=sha256(args.manifest),windows=len(dataset),songs=dataset.manifest['song_count'],
               schedule_source='zero_action' if args.mode=='native' else ('explicit' if schedules else 'observed_external_controls')))


def prepare_test(args):
    """Re-encode supplied original grids; never reuse legacy latent dimensions."""
    output=new_output(args.output)
    codec,_=load_symbolic_codec(args.codec);codec.to(args.device).eval().requires_grad_(False)
    index=read_json(args.index)['phrases'];groups={}
    for row in index:groups.setdefault(row['song_id'],[]).append(row)
    (output/'test').mkdir()
    for song,rows in sorted(groups.items()):
        latents=[];controls=[];grids=[];bars=[]
        for row in sorted(rows,key=lambda r:r['phrase_start_bar']):
            payload=np.load(Path(args.phrase_root)/'test'/row['relative_path'],allow_pickle=True).item()
            grid=np.stack([np.load(Path(args.segment_root)/'test'/name,allow_pickle=True).item()['segment_tensor']
                           for name in payload['segment_relative_paths']]).astype(np.float32)
            if grid.shape!=(4,6,32,128,3) or not np.isfinite(grid).all() or grid.min()<0 or grid.max()>1:
                raise ValueError('Invalid supplied symbolic segment grid')
            with torch.inference_mode():
                z=codec.encoder(torch.from_numpy(grid).to(args.device))['latent'].cpu().numpy()
            latents.append(z);controls.append(payload['member_controls']);grids.append(grid);bars.append(row['phrase_start_bar'])
        np.savez_compressed(output/'test'/f'{song}.npz',latents=np.stack(latents),controls=np.stack(controls),
                            segments=np.stack(grids),start_bars=np.array(bars))
        print(song,flush=True)
    write_json(output/'manifest.json',dict(schema='music-world-model-cache',codec_sha256=sha256(args.codec),
               phrase_index_sha256=sha256(args.index),split='test',songs=len(groups),phrases=len(index)))


def score(args):
    from evaluation.world_model.seven import score_grids
    config=read_json(args.config)
    entries=read_json(args.predictions)
    cohort=read_json(args.manifest)
    if cohort['split']!='test':raise ValueError('Score against the fixed test cohort')
    lookup={r['sample_id']:r for r in cohort['windows']}
    seen={};records=[];references={}
    for entry in entries:
        sample=entry['sample_id'];method=entry['method'];setting=entry.get('setting','fixed')
        if sample not in lookup:raise ValueError('Prediction is outside the fixed test cohort')
        key=(method,setting,sample)
        if key in seen:raise ValueError('Duplicate method/setting/window prediction')
        seen[key]=True
        path=Path(entry['file'])
        if not path.is_absolute():path=Path(args.predictions).parent/path
        with np.load(path,allow_pickle=False) as d:
            pred,ref=d['prediction'],d['reference']
        if pred.shape!=ref.shape:raise ValueError('Prediction/reference shapes differ')
        import hashlib
        digest=hashlib.sha256(np.ascontiguousarray(ref).tobytes()).hexdigest()
        if sample in references and references[sample] != (ref.shape,digest):
            raise ValueError('Methods must use identical aligned reference grids')
        references[sample]=(ref.shape,digest)
        if pred.shape==(4,6,32,128,3):pred,ref=pred[None],ref[None]
        if len(pred)!=cohort['horizon_phrases']:raise ValueError('Prediction horizon differs from cohort')
        for h,(p,r) in enumerate(zip(pred,ref,strict=True)):
            metrics=score_grids(p,r)['scalars']
            from .evaluation import activity_f1
            from evaluation.world_model.seven import METRICS
            values={k:metrics[k] for k in METRICS};values['activity_f1']=activity_f1(p,r)
            records.append(dict(path=method,setting=setting,sample_id=sample,song_id=lookup[sample]['song_id'],
                                phrase=h+1,terminal=h==len(pred)-1,metrics=values))
    for method,setting in {(k[0],k[1]) for k in seen}:
        if {k[2] for k in seen if k[:2]==(method,setting)}!=set(lookup):
            raise ValueError('Every method/setting must contain the complete fixed cohort')
    if not records:raise ValueError('No predictions')
    output=new_output(args.output)
    write_json(output/'records.json',records)
    write_json(output/'summary.json',aggregate(records,resamples=config['bootstrap_resamples'],seed=config['bootstrap_seed']))


def verify(args):
    dataset=WindowDataset(args.cache,args.manifest,expected_split=args.split)
    horizon=dataset.manifest.get('horizon_phrases',4)
    for i in range(len(dataset)):
        dataset.batch([i],horizon=horizon,decoded=args.decoded)
    print(json.dumps(dict(split=dataset.split,windows=len(dataset),songs=dataset.manifest['song_count'],horizon=horizon)))


@torch.inference_mode()
def infer(args):
    from music_world_model.representations.midi_export import export_midi
    model,saved=load_guided_checkpoint(args.checkpoint,args.device,with_codec=True,codec_checkpoint=args.codec)
    if model.parent_kind!='action_conditioned':raise ValueError('Use the action-conditioned guide checkpoint')
    out=new_output(args.output)
    with np.load(args.prefix,allow_pickle=False) as d:
        history={k:torch.from_numpy(d[k].astype(np.float32))[None].to(args.device) for k in ('latents','controls')}
    command=read_json(args.command)
    actions=torch.tensor(command['actions'],dtype=torch.float32,device=args.device)
    controls=command.get('controls')
    if actions.ndim!=2 or len(actions)<1 or actions.shape[1]!=8:raise ValueError('actions must have shape [phrases,8]')
    if controls is not None:
        controls=torch.tensor(controls,dtype=torch.float32,device=args.device)
        if controls.shape!=(len(actions),4,8):raise ValueError('controls must have shape [phrases,4,8]')
    state=model.observe(history);model.eval();grids=[];used=[];latents=[]
    for h in range(len(actions)):
        condition=midi_conditions([command.get('history_tracks',[])],[command.get('guide_tracks',[])],args.device,phrase=h)
        state,pred=model.step(state,condition,action=actions[h:h+1],
                              controls=None if controls is None else controls[h:h+1],use_bhc=args.bhc)
        grids.append(model.base.decode(pred).sigmoid()[0].cpu().numpy())
        used.append(pred.member_controls[0].cpu().numpy());latents.append(pred.pred_latents[0].cpu().numpy())
    grids=np.concatenate(grids);used=np.concatenate(used)
    np.savez_compressed(out/'generated.npz',segments=grids,controls=used,latents=np.concatenate(latents))
    export_midi(grids,used,out/'generated.mid')
    write_json(out/'run.json',dict(checkpoint_sha256=sha256(args.checkpoint),command=command,bhc=args.bhc))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    for name,func in [('train',train),('train-guide',train_guide),('evaluate',evaluate),('statistics',statistics),('verify',verify)]:
        p=sub.add_parser(name);p.set_defaults(func=func)
        p.add_argument('--cache',required=True);p.add_argument('--manifest',required=True)
        if name!='verify':p.add_argument('--output',required=True)
        if name in ('train','train-guide','evaluate'):
            p.add_argument('--device',default='cpu');p.add_argument('--config',required=True)
            p.add_argument('--codec',required=name=='train')
        if name=='train':p.add_argument('--statistics',required=True)
        if name=='train-guide':p.add_argument('--parent',required=True);p.add_argument('--examples',required=True)
        if name=='evaluate':
            p.add_argument('--checkpoint',required=True);p.add_argument('--mode',choices=['native','long'],required=True)
            p.add_argument('--schedule')
        if name=='verify':p.add_argument('--split',choices=['train','validation','test'],required=True);p.add_argument('--decoded',action='store_true')
    p=sub.add_parser('score');p.set_defaults(func=score)
    for arg in ('predictions','manifest','config','output'):p.add_argument('--'+arg,required=True)
    from .prepare import prepare_train, prepare_test_midi
    p=sub.add_parser('prepare-train');p.set_defaults(func=prepare_train)
    for arg in ('input-root','codec','manifest','output'):p.add_argument('--'+arg,required=True)
    p.add_argument('--device',default='cpu');p.add_argument('--batch-size',type=int,default=8)
    p=sub.add_parser('prepare-test-midi');p.set_defaults(func=prepare_test_midi)
    for arg in ('input-root','codec','index','output'):p.add_argument('--'+arg,required=True)
    p.add_argument('--device',default='cpu');p.add_argument('--batch-size',type=int,default=8)
    p=sub.add_parser('infer');p.set_defaults(func=infer)
    for arg in ('checkpoint','prefix','command','output'):p.add_argument('--'+arg,required=True)
    p.add_argument('--codec');p.add_argument('--device',default='cpu');p.add_argument('--bhc',action='store_true')
    p=sub.add_parser('prepare-test');p.set_defaults(func=prepare_test)
    for arg in ('phrase-root','segment-root','codec','index','output'):p.add_argument('--'+arg,required=True)
    p.add_argument('--device',default='cpu')
    args=parser.parse_args();args.func(args)


if __name__=='__main__':main()
