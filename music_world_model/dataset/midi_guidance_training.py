"""Strictly separate known MIDI conditions from full-arrangement supervision."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import torch
from music_world_model.representations.schema import CANONICAL_TRACKS
from music_world_model.world.structured.data import read_json,file_sha256


def event_tokens(tracks,*,coverage=None,phrase=0):
    cat=[];features=[]
    def add(stem,n,kind,slot):
        start=n['onset_step']/128-phrase;duration=(n['offset_step']-n['onset_step'])/128
        cat.append([int(n.get('pitch',128)),int(stem.get('program',128)),kind,slot])
        features.append([start,duration,float(n.get('velocity',0))/127,float(stem.get('is_drum',False)),float(n.get('carry_in',False)),float(n.get('open_end',False)),float(kind==1)])
    for slot,track in enumerate(tracks):
        if slot>=64:raise ValueError('Too many MIDI stems; do not truncate')
        for n in track['notes']:add(track,n,0,slot)
    if coverage is not None:
        scope,stem,slot=coverage
        add(stem,dict(onset_step=scope[0],offset_step=scope[1]),1,slot)
    if not cat:add({},dict(onset_step=0,offset_step=0),2,64)
    return np.array(cat,np.int64),np.array(features,np.float32)


def pack_tokens(items,device):
    length=max(len(x[0]) for x in items);b=len(items)
    cat=np.zeros((b,length,4),np.int64);f=np.zeros((b,length,7),np.float32);mask=np.ones((b,length),bool)
    for i,(c,v) in enumerate(items):cat[i,:len(c)]=c;f[i,:len(c)]=v;mask[i,:len(c)]=False
    return dict(categorical=torch.from_numpy(cat).to(device),continuous=torch.from_numpy(f).to(device),padding_mask=torch.from_numpy(mask).to(device))


def conditions(examples,modes,device,*,phrase=0,history_only=False,guide_override=None):
    # This function deliberately touches only each example's inputs.
    histories=[];guides=[]
    for i,(example,mode) in enumerate(zip(examples,modes,strict=True)):
        inp=example['inputs'];tracks=inp['tracks']['tracks'];histories.append(event_tokens(tracks,phrase=phrase))
        g=deepcopy(inp['guides'][mode] if guide_override is None else guide_override[i])
        if history_only or phrase>0 or not g['available']:
            guides.append(event_tokens([],phrase=phrase));continue
        stem=g['source_stem'];ids=[t['stem_id'] for t in tracks]
        slot=ids.index(stem['stem_id']) if stem['stem_id'] in ids else 64
        if slot==64:raise ValueError('Guide stem must exist in the observed history')
        guide_track=dict(stem,notes=g['notes']);c,f=event_tokens([guide_track],coverage=(g['scope_steps'],stem,slot),phrase=phrase)
        c[:,3]=slot;guides.append((c,f))
    return dict(history=pack_tokens(histories,device),guide=pack_tokens(guides,device))


def load_examples(root,split):
    root=Path(root);rows=[json.loads(x) for x in (root/f'{split}.jsonl').read_text().splitlines()];groups={}
    for row in rows:groups.setdefault(row['sample_id'].rsplit('/',1)[0],[]).append(row)
    result=[]
    for wid,variants in groups.items():
        row=variants[0];provenance=read_json(root/row['provenance'])
        assert file_sha256(root/row['labels']['path'])==row['labels']['sha256']
        assert file_sha256(root/row['inputs']['history'])==provenance['history_sha256']
        with np.load(root/row['inputs']['history']) as z:history={k:z[k].copy() for k in z.files}
        with np.load(root/row['labels']['path']) as z:labels={k:z[k].copy() for k in z.files}
        guides={v['condition']:read_json(root/v['inputs']['guide']) for v in variants}
        result.append(dict(id=wid,song=row['song_id'],split=split,
            inputs=dict(history=history,tracks=read_json(root/row['inputs']['history_tracks']),guides=guides),
            labels=labels,guide_role=CANONICAL_TRACKS.index(provenance['canonical_target_role']),provenance=provenance))
    return result


def history_batch(examples,device):
    return {key:torch.from_numpy(np.stack([x['inputs']['history'][key] for x in examples])).to(device)
            for key in ('latents','observed_controls')}


def label_batch(examples,device):
    return {key:torch.from_numpy(np.stack([x['labels'][key] for x in examples])).to(device)
            for key in ('target_latents','target_segments','realized_controls')}


def known_onsets(examples,modes,device,*,phrase=0):
    mask=torch.zeros((len(examples),4,6,32,128),dtype=torch.bool,device=device)
    if phrase:return mask
    for i,(e,mode) in enumerate(zip(examples,modes,strict=True)):
        for n in e['inputs']['guides'][mode]['notes']:
            if n['carry_in']:continue
            t=n['onset_step'];mask[i,t//32,e['guide_role'],t%32,n['pitch']]=True
    return mask
