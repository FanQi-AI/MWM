"""Analytical counterexamples, MIDI boundaries, and shared-denominator tests."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from metrics import PROTOCOL, groove_metrics, pitch_metrics, score_window
from recompute import aggregate, load_features, run, validate_manifest


def beat(bars=8):
    g = np.zeros((bars, 16), dtype=bool)
    g[:, ::4] = True
    return g


def counts(pitches):
    return np.bincount(np.asarray(pitches, dtype=int) % 12, minlength=12)


DIATONIC = counts([60, 62, 64, 65, 67, 69, 71])


@pytest.mark.parametrize("fill", [0, 1])
def test_constant_onset_counterexamples_are_not_perfect(fill):
    result = groove_metrics(np.full((8, 16), fill))
    assert result['gc_adjacent_cell_legacy'] == 1
    assert result['gc_adjacent_bar_uncorrected'] == 1
    assert result['gc_kappa'] == 0
    assert result['informative_bar_pair_fraction'] == 0


def test_repeatable_beat_is_perfect_but_phase_randomization_averages_zero():
    assert groove_metrics(beat())['gc_kappa'] == 1
    assert groove_metrics(beat())['gc_adjacent_cell_legacy'] < .6
    scores = [groove_metrics(np.stack([beat()[0], np.roll(beat()[0], shift)]))['gc_kappa']
              for shift in range(16)]
    assert np.mean(scores) == pytest.approx(0, abs=1e-14)


def test_negative_agreement_is_preserved_and_silent_pairs_are_not_dropped():
    alternating = np.arange(16) % 2
    assert groove_metrics(np.stack([alternating, 1-alternating]))['gc_kappa'] == -1
    g = beat()
    g[4:] = False
    assert groove_metrics(g)['gc_kappa'] == pytest.approx(3/7)


def test_pitch_collapse_and_unrestricted_chromaticity_against_diatonic_reference():
    single = score_window(beat(), counts([60]*100), beat(), DIATONIC)
    assert single['scale_coverage'] == 1
    assert single['effective_pitch_classes'] == 1
    assert single['pitch_diversity_match'] == pytest.approx(1/7)
    assert single['sc_diversity'] == pytest.approx(1/7)
    matched = score_window(beat(), DIATONIC, beat(), DIATONIC)
    assert matched['sc_diversity'] == pytest.approx(1)
    chromatic = score_window(beat(), counts(range(12)), beat(), DIATONIC)
    assert chromatic['scale_coverage'] == pytest.approx(7/12)
    assert chromatic['pitch_diversity_match'] == pytest.approx(7/12)
    assert chromatic['sc_diversity'] == pytest.approx((7/12)**2)


def test_simple_reference_is_not_penalized_merely_for_being_simple():
    for pitches in ([60], [60, 64, 67]):
        c = counts(pitches)
        assert score_window(beat(), c, beat(), c)['sc_diversity'] == pytest.approx(1)


def test_pitch_eligibility_uses_reference_and_empty_predictions_score_zero():
    empty = np.zeros(12, dtype=int)
    assert pitch_metrics(empty)['scale_coverage'] is None
    result = score_window(beat(), empty, beat(), DIATONIC)
    assert result['sc_diversity'] == 0
    assert result['pitch_diversity_match'] == 0
    assert score_window(beat(), DIATONIC, beat(), empty)['sc_diversity'] is None


def test_transposition_and_event_replication_invariance():
    # SC_D still measures coverage/diversity, not correct key or note order.
    a = score_window(beat(), DIATONIC, beat(), DIATONIC)
    b = score_window(beat(), np.roll(DIATONIC, 3)*100, beat(), DIATONIC)
    assert a['sc_diversity'] == pytest.approx(b['sc_diversity'])


@pytest.mark.parametrize("bad", [np.ones((8, 15)), np.full((8, 16), .5),
                                 np.full((8, 16), np.nan)])
def test_invalid_or_unquantized_onsets_are_rejected(bad):
    with pytest.raises(ValueError):
        groove_metrics(bad)


def test_midi_carry_in_drums_and_right_boundary(tmp_path):
    import miditoolkit
    midi = miditoolkit.MidiFile(ticks_per_beat=480)
    piano = miditoolkit.Instrument(program=0)
    piano.notes = [miditoolkit.Note(80, 60, 1800, 2100),
                   miditoolkit.Note(80, 62, 1920, 2200),
                   miditoolkit.Note(80, 64, 17280, 17600)]
    drums = miditoolkit.Instrument(program=0, is_drum=True)
    drums.notes = [miditoolkit.Note(80, 36, 2400, 2520)]
    midi.instruments = [piano, drums]
    path = tmp_path/'example.mid'
    midi.dump(str(path))
    g, c, _ = load_features({'path': str(path), 'start_bar': 1}, tmp_path, 8)
    assert np.array_equal(c, counts([60, 62]))
    assert g.sum() == 2 and g[0, 0] and g[0, 4]
    # Carry-only music retains pitch information without inventing a note-on.
    piano.notes = [miditoolkit.Note(80, 60, 1800, 2100)]
    midi.instruments = [piano]
    midi.dump(str(path))
    g, c, _ = load_features({'path': str(path), 'start_bar': 1}, tmp_path, 8)
    assert not g.any() and c[0] == 1
    midi.time_signature_changes = [miditoolkit.TimeSignature(3, 4, 0)]
    midi.dump(str(path))
    with pytest.raises(ValueError, match='4/4'):
        load_features({'path': str(path)}, tmp_path, 8)


def test_equal_song_weighting_and_shared_failure_exclusion():
    records = []
    samples = [('a', 'w1', '0', 1), ('a', 'w1', '1', 0),
               ('a', 'w2', '0', 0), ('b', 'w3', '0', 1)]
    for model in ['A', 'B']:
        for song, window, seed, value in samples:
            records.append(dict(model=model, cohort='test', song_id=song,
                                window_id=window, seed=seed, status='complete',
                                metrics={k: value for k in ('gc_kappa','sc_diversity','pitch_diversity_match')}))
    summary, _ = aggregate(records, ['A','B'], 100, 0)
    assert all(row['mean'] == pytest.approx(.625) for row in summary)
    records[-1]['status'] = 'failed'
    summary, _ = aggregate(records, ['A','B'], 100, 0)
    assert all(row['mean'] == pytest.approx(.25) for row in summary)
    assert all(row['eligible_windows'] == 2 for row in summary)
    assert all(row['eligible_songs'] == 1 for row in summary)
    assert all(row['ci95'] is None and row['song_sd'] is None for row in summary)


def test_portable_cli_records_sources_and_never_overwrites(tmp_path):
    np.savez(tmp_path/'reference.npz', onsets=beat(), pitch_class_counts=DIATONIC)
    np.savez(tmp_path/'mono.npz', onsets=np.zeros((8,16)), pitch_class_counts=counts([60]*40))
    manifest = {'schema': PROTOCOL, 'bars': 8, 'models': ['structured','collapsed'], 'records': []}
    for model, file in [('structured','reference.npz'), ('collapsed','mono.npz')]:
        manifest['records'].append(dict(model=model, cohort='fixture', song_id='song',
            window_id='window', seed='0', status='complete', prediction={'path': file},
            reference={'path':'reference.npz'}))
    path = tmp_path/'manifest.json'
    path.write_text(json.dumps(manifest))
    before = (tmp_path/'reference.npz').read_bytes()
    subprocess.run([sys.executable, str(HERE/'recompute.py'), '--manifest', str(path),
                    '--output', str(tmp_path/'result'), '--bootstrap', '100'],
                   cwd=tmp_path, check=True, capture_output=True, text=True)
    summary = json.loads((tmp_path/'result/summary.json').read_text())
    scores = {(r['model'],r['metric']):r['mean'] for r in summary}
    assert scores['collapsed','gc_kappa'] == 0
    assert scores['collapsed','sc_diversity'] == pytest.approx(1/7)
    assert scores['structured','gc_kappa'] == 1
    assert (tmp_path/'reference.npz').read_bytes() == before
    with pytest.raises(FileExistsError):
        run(path, tmp_path/'result')
    manifest['records'].append(manifest['records'][0])
    with pytest.raises(ValueError, match='Duplicate'):
        validate_manifest(manifest)
