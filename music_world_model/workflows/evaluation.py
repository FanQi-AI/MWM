"""Paired TT/PP/BHC evaluation with private generated histories."""
from copy import deepcopy
from collections import defaultdict
import numpy as np
import torch
from evaluation.world_model.seven import score_grids, METRICS, DIRECTIONS


def external_schedule(batch):
    controls = batch['future_controls'].clone()
    previous = torch.cat((batch['context_controls'][:, -1:].mean(2), controls[:, :-1].mean(2)), dim=1)
    return controls.mean(2)-previous, controls


def activity_f1(probabilities, reference):
    pred = (probabilities[..., :2] >= .5).any(-1)
    truth = (reference[..., :2] > .5).any(-1)
    tp = int((pred & truth).sum())
    fp, fn = int((pred & ~truth).sum()), int((~pred & truth).sum())
    denominator = 2*tp+fp+fn
    return 2*tp/denominator if denominator else 1.


@torch.no_grad()
def paired_rollout(model, batch, *, actions, controls, horizon, condition_provider=None,
                   paths=('TT', 'PP', 'BHC')):
    """Only TT sees reference global latents, solely through teacher_slow.

    The external schedule is fixed before paths diverge. Fast-state history is
    always generated, and all predicted non-slow plan branches remain active.
    """
    base = model.base if hasattr(model, 'parent_kind') else model
    if not base.config.action_conditioned:
        raise ValueError('Evaluation requires an action-conditioned checkpoint')
    if base.codec is None:
        raise ValueError('Evaluation requires the checkpoint-matched frozen codec')
    b = len(batch['context_latents'])
    if actions.shape != (b,horizon,8) or (controls is not None and controls.shape != (b,horizon,4,8)):
        raise ValueError('Schedule does not match the requested rollout')
    if not torch.isfinite(actions).all() or (controls is not None and not torch.isfinite(controls).all()):
        raise ValueError('Nonfinite schedule')
    start = base.observe(dict(latents=batch['context_latents'], controls=batch['context_controls']))
    states = {name:deepcopy(start) for name in paths}
    records = []
    model.eval()
    for step in range(horizon):
        outputs, logits = {}, {}
        for name in paths:
            kwargs = dict(action=actions[:,step], controls=None if controls is None else controls[:,step],
                          use_bhc=name=='BHC')
            if name == 'TT':
                kwargs['teacher_slow'] = batch['future_latents'][:,step,:,:base.config.slow_dim]
            if condition_provider is not None:
                kwargs['condition'] = condition_provider(name,step,states[name])
            states[name], output = model.step(states[name], **kwargs)
            if not torch.isfinite(output.pred_latents).all():
                raise FloatingPointError('Nonfinite recursive state')
            outputs[name] = output
            logits[name] = base.decode(output)
            if not torch.isfinite(logits[name]).all():
                raise FloatingPointError('Nonfinite decoder output')
        for name in paths:
            probability = logits[name].sigmoid().cpu().numpy()
            for i in range(b):
                scored = score_grids(probability[i], batch['grids'][i,step])
                values = {key:scored['scalars'][key] for key in METRICS}
                values['activity_f1'] = activity_f1(probability[i], batch['grids'][i,step])
                if 'TT' in paths:
                    values['latent_rms_to_tt'] = float((outputs[name].pred_latents[i]-outputs['TT'].pred_latents[i]).double().square().mean().sqrt())
                    values['logit_rms_to_tt'] = float((logits[name][i]-logits['TT'][i]).double().square().mean().sqrt())
                records.append(dict(batch_index=i, path=name, phrase=step+1, terminal=step==horizon-1,
                                    metrics=values, sc_gc_diagnostics=scored['sc_gc_diagnostics']))
    return records, states


def _mean(values):
    values = [x for x in values if x is not None]
    return float(np.mean(values)) if values else None


def aggregate(records, *, resamples=10000, seed=0):
    """Phrases -> windows -> settings -> songs; paired song bootstrap."""
    windows = defaultdict(list)
    for row in records:
        windows[(row['path'],row['song_id'],row['setting'],row['sample_id'])].append(row)
    settings = defaultdict(list)
    for (path,song,setting,_), rows in windows.items():
        keys = rows[0]['metrics'].keys()
        values = {k:_mean([r['metrics'][k] for r in rows]) for k in keys}
        values['terminal_f1'] = _mean([r['metrics']['activity_f1'] for r in rows if r['terminal']])
        settings[path,song,setting].append(values)
    songs = defaultdict(list)
    for (path,song,_),rows in settings.items():
        songs[path,song].append({k:_mean([r[k] for r in rows]) for k in rows[0]})
    by_path = defaultdict(dict)
    for (path,song),rows in songs.items():
        by_path[path][song] = {k:_mean([r[k] for r in rows]) for k in rows[0]}
    def stats(values):
        values = np.array([v for v in values if v is not None], dtype=float)
        if not len(values):
            return dict(mean=None,sd=None,ci95=None,songs=0)
        rng = np.random.default_rng(seed)
        means = [float(values[rng.integers(len(values),size=len(values))].mean()) for _ in range(resamples)]
        return dict(mean=float(values.mean()),sd=float(values.std(ddof=1)) if len(values)>1 else 0.,
                    ci95=np.quantile(means,[.025,.975]).tolist(),songs=len(values))
    summary = {path:{k:stats([v[k] for v in rows.values()]) for k in next(iter(rows.values()))}
               for path,rows in by_path.items()}
    contrasts = {}
    for first, second in [('BHC','PP'),('TT','PP'),('BHC','TT')]:
        if first not in by_path or second not in by_path:
            continue
        if set(by_path[first]) != set(by_path[second]):
            raise ValueError('Paired methods have different song IDs')
        contrasts[first+'_minus_'+second] = {
            k:stats([by_path[first][song][k]-by_path[second][song][k]
                     for song in by_path[first]
                     if by_path[first][song][k] is not None and by_path[second][song][k] is not None])
            for k in next(iter(by_path[first].values()))}
    return dict(scores=summary,paired_contrasts=contrasts,song_scores=dict(by_path),
                metric_directions=DIRECTIONS,bootstrap_resamples=resamples,bootstrap_seed=seed,
                aggregation='phrases/windows/settings within songs; equal song weight')
