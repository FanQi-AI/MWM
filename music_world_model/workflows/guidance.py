"""Multi-track MIDI conditions with explicit known coverage and phrase timing."""
import numpy as np
from music_world_model.dataset.midi_guidance_training import event_tokens, pack_tokens


def _tokens(tracks, phrase, *, guide):
    items = []
    slots = set()
    for track in tracks:
        slot = int(track['slot'])
        if not 0 <= slot < 64 or slot in slots:
            raise ValueError('Track slots must be unique integers in 0..63')
        slots.add(slot)
        notes = track['notes']
        if guide:
            lo, hi = track['scope_steps']
            if not np.isfinite([lo, hi]).all() or lo >= hi:
                raise ValueError('Guide coverage must be a nonempty finite interval')
            left, right = max(lo, phrase*128), min(hi, (phrase+1)*128)
            if left >= right:
                continue
            clipped = []
            for note in notes:
                if note['offset_step'] <= note['onset_step']:
                    raise ValueError('A note must have positive duration')
                if note['onset_step'] < lo or note['offset_step'] > hi:
                    raise ValueError('Guide notes must lie inside their supplied coverage')
                if note['onset_step'] < right and note['offset_step'] > left:
                    clipped.append(dict(note, onset_step=max(note['onset_step'], left),
                                        offset_step=min(note['offset_step'], right),
                                        carry_in=note.get('carry_in', False) or note['onset_step'] < left))
            track = dict(track, notes=clipped)
            coverage = ([left, right], track, slot)
        else:
            coverage = None
        cat, continuous = event_tokens([track], coverage=coverage, phrase=phrase)
        cat[:, 3] = slot
        items.append((cat, continuous))
    if not items:
        return event_tokens([], phrase=phrase)
    return np.concatenate([x[0] for x in items]), np.concatenate([x[1] for x in items])


def midi_conditions(histories, guides, device='cpu', *, phrase=0):
    """Times are sixteenth-note indices relative to the first generated phrase.

    History and guides are explicit inputs; this function never reads labels.
    Multiple stems share attention. Role queries do not impose hard isolation.
    """
    if len(histories) != len(guides) or not histories:
        raise ValueError('Nonempty history and guide batches must align')
    return dict(history=pack_tokens([_tokens(x, phrase, guide=False) for x in histories], device),
                guide=pack_tokens([_tokens(x, phrase, guide=True) for x in guides], device))
