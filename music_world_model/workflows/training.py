"""Action-conditioned predictor and frozen-parent MIDI branch training."""
import torch
from music_world_model.world.data import teacher_plan, observed_action


def loss(world, b, weights):
    state = world.observe(dict(latents=b['context_latents'], controls=b['context_controls']))
    action = observed_action(b, 0) if world.config.action_conditioned else None
    _, output = world.step(state, action=action, controls=b['future_controls'][:, 0], use_bhc=False)
    plan = output.planner_output
    target = teacher_plan(b, 0, world.config.slow_dim)
    s = world.config.slow_dim
    std = world.latent_std
    control_std = world.control_std
    # Density std in phrase controls has the same units as density itself.
    phrase_std = torch.cat([control_std[:2], control_std[1:2], control_std[2:]])
    def mse(p, g, scale):
        return ((p-g)/scale).square().mean()
    terms = dict(
        global_state=mse(output.pred_latents[..., :s], b['future_latents'][:, 0, :, :s], std[:s]),
        detail_state=mse(output.pred_latents[..., s:], b['future_latents'][:, 0, :, s:], std[s:]),
        global_plan=mse(plan.global_plan, target.global_plan, torch.cat([std[:s], phrase_std])),
        slow_plan=mse(plan.slow_plan, target.slow_plan, std[:s]),
        member_plan=mse(plan.member_plan, target.member_plan, torch.cat([control_std, std])),
        horizon_plan=mse(plan.horizon_plan, target.horizon_plan, torch.cat([phrase_std, std[:s]])),
        member_controls=mse(plan.member_plan[..., :8], target.member_plan[..., :8], control_std))
    return sum(weights[k]*v for k, v in terms.items()), terms



def guide_loss(model, batch, condition, guide_tracks, weights):
    """Train the guide attention branch; the action-conditioned parent is frozen."""
    import torch.nn.functional as F
    from music_world_model.world.lead_local_planner import balanced_note_bce
    state = model.base.observe(dict(latents=batch['context_latents'], controls=batch['context_controls']))
    action = observed_action(batch, 0)
    controls = batch['future_controls'][:,0]
    _, out = model.step(state,condition,action=action,controls=controls)
    target = batch['future_latents'][:,0]
    offset = model.offset
    mse = lambda z: ((z[...,offset:]-target[...,offset:])/model.latent_std[offset:]).square().mean()
    logits = model.base.decode(out)
    truth = torch.as_tensor(batch['grids'][:,0],device=logits.device)
    events = torch.stack((logits[...,0],torch.maximum(logits[...,0],logits[...,1])),-1)
    targets = torch.stack((truth[...,0]>.5,(truth[...,:2]>.5).any(-1)),-1)
    known = torch.zeros_like(targets[...,0])
    background = torch.ones((len(target),6),dtype=torch.bool,device=logits.device)
    for i, tracks in enumerate(guide_tracks):
        for track in tracks:
            role = int(track['role'])
            if not 0 <= role < 6:
                raise ValueError('Guide supervision needs a canonical role in 0..5')
            background[i,role] = False
            for note in track['notes']:
                t = int(note['onset_step'])
                if 0 <= t < 128 and not note.get('carry_in',False):
                    known[i,t//32,role,t%32,int(note['pitch'])] = True
    with torch.no_grad():
        _, reference = model.base.step(state,action=action,controls=controls)
        reference_probability = model.base.decode(reference).sigmoid()
    difference = (logits[...,:2].sigmoid()-reference_probability[...,:2]).square().permute(0,2,1,3,4,5)
    terms = dict(plan=mse(out.planner_output.member_plan[...,8:]),state=mse(out.pred_latents),
                 notes=balanced_note_bce(events,targets),
                 guide=F.softplus(-logits[...,0][known]).mean() if known.any() else logits.sum()*0,
                 background=difference[background].mean() if background.any() else logits.sum()*0)
    return sum(weights[k]*v for k,v in terms.items()),terms
