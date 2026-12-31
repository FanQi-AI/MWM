"""CPU formula/edge-case tests for the versioned five objective metrics."""

import json

import numpy as np
import pytest

from evaluation.world_model.events import ROLES, extract_events
from evaluation.world_model.objective import (
    MAIN_METRICS,
    histogram_jsd,
    objective_metrics,
    role_structure_matrix,
    self_similarity,
    structure_comparison,
)


HARMONIC = tuple(role for role in ROLES if role != "drums")
EPSILON = 1e-8


def events(notes=(), *, bars=3, carry=()):
    grid = np.zeros((len(ROLES), 16 * bars, 128, 3), dtype=np.float32)
    for role, pitch, start, duration in notes:
        role = ROLES.index(role) if isinstance(role, str) else role
        grid[role, start, pitch, 0] = 1
        grid[role, start + 1 : start + duration, pitch, 1] = 1
    for role, pitch, start, duration in carry:
        role = ROLES.index(role) if isinstance(role, str) else role
        grid[role, start : start + duration, pitch, 1] = 1
    return extract_events(grid, prediction=True)


def metrics(pred, gt, **overrides):
    return objective_metrics(
        pred, gt, role_names=ROLES, harmonic_roles=HARMONIC, **overrides
    )


def independent_jsd(p, q, smoothing=EPSILON):
    p, q = np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64)
    if not p.any() or not q.any():
        return float(bool(p.any()) != bool(q.any()))
    p = (p + smoothing) / (p + smoothing).sum()
    q = (q + smoothing) / (q + smoothing).sum()
    m = (p + q) / 2
    return 0.5 * np.dot(p, np.log2(p / m)) + 0.5 * np.dot(q, np.log2(q / m))


def test_identical_music_has_zero_five_errors_and_json_ready_arrays():
    sample = events(
        [
            ("melody", 60, 0, 8),
            ("bass", 48, 0, 16),
            ("melody", 64, 18, 5),
            ("chords", 67, 34, 10),
        ]
    )
    result = metrics(sample, sample)
    assert all(result["scalars"][key] == 0 for key in MAIN_METRICS)
    assert result["scalars"]["ssc"] == pytest.approx(1.0)
    assert result["scalars"]["tsse_valid"] == result["scalars"]["ssc_valid"] == 1
    assert np.asarray(result["arrays"]["bar_features_pred"]).shape == (3, 41)
    assert list(result["per_role"]) == list(ROLES)
    json.dumps(result, allow_nan=False)


def test_empty_histograms_are_not_smoothed_into_uniform_distributions():
    both = histogram_jsd([0, 0], [0, 0])
    assert both == {
        "jsd": 0.0,
        "empty_empty": 1.0,
        "one_empty": 0.0,
        "both_nonempty": 0.0,
    }
    one = histogram_jsd([0, 0], [1, 1])
    assert one == {
        "jsd": 1.0,
        "empty_empty": 0.0,
        "one_empty": 1.0,
        "both_nonempty": 0.0,
    }
    assert histogram_jsd([1, 1], [0, 0]) == one
    assert histogram_jsd([1, 0], [0, 1])["jsd"] == pytest.approx(
        independent_jsd([1, 0], [0, 1]), abs=1e-15
    )
    assert 0 < histogram_jsd([1, 0], [0, 1])["jsd"] < 1


def test_all_silence_explicit_coverage_ssm_and_undefined_correlation():
    result = metrics(events(), events())
    assert all(result["scalars"][key] == 0 for key in MAIN_METRICS)
    assert result["scalars"]["rhythm_jsd_empty_empty_count"] == 6
    assert result["scalars"]["chroma_jsd_empty_empty_count"] == 3
    assert result["scalars"]["rbde_empty_empty_count"] == 6
    assert result["scalars"]["ssc"] is None and result["scalars"]["ssc_valid"] == 0
    assert result["scalars"]["ssc_gt_constant"] == 1
    assert np.array_equal(result["arrays"]["ssm_pred"], np.ones((3, 3)))
    assert not np.asarray(result["arrays"]["bar_features_pred"]).any()
    assert not np.asarray(result["arrays"]["role_structure_matrix_pred"]).any()
    json.dumps(result, allow_nan=False)


def test_one_empty_rhythm_role_and_one_empty_chroma_bar_have_maximum_distance():
    music = events([("melody", 60, 0, 8)])
    result = metrics(music, events())
    assert result["scalars"]["rhythm_jsd"] == 1 / 6
    assert result["scalars"]["chroma_jsd"] == 1 / 3
    assert result["per_role"]["melody"]["rhythm_jsd"] == 1
    assert result["per_role"]["melody"]["rhythm_one_empty"] == 1
    assert result["arrays"]["chroma_jsd_per_bar"] == [1, 0, 0]
    assert result["scalars"]["role_structure_error"] > 1e8  # No error clipping.
    assert metrics(events(), music)["scalars"]["rhythm_jsd"] == 1 / 6


def test_density_is_activity_per_bar_and_equal_roles_not_event_weighted():
    dense = [("chords", pitch, 0, 16) for pitch in range(48, 72)]
    gt = events(dense + [("melody", 60, 0, 4)], bars=2)
    pred = events(dense + [("melody", 60, 0, 8)], bars=2)
    result = metrics(pred, gt)
    expected = abs(np.log((4 + EPSILON) / (2 + EPSILON)))
    assert result["per_role"]["melody"]["activity_density_pred"] == 4
    assert result["per_role"]["melody"]["activity_density_gt"] == 2
    assert result["per_role"]["melody"]["rbde"] == expected
    assert result["scalars"]["rbde"] == expected / 6
    assert result["per_role"]["chords"]["rbde"] == 0


def test_rhythm_is_six_role_equal_mean_and_within_bar_phase():
    dense = [
        ("chords", pitch, time, 1)
        for pitch in range(48, 72)
        for time in (0, 4, 8, 12, 16, 20, 24, 28)
    ]
    gt = events(dense + [("melody", 60, 0, 1)], bars=2)
    pred = events(dense + [("melody", 60, 17, 1)], bars=2)
    result = metrics(pred, gt)
    h0, h1 = np.eye(16)[0], np.eye(16)[1]
    expected = independent_jsd(h1, h0)
    assert result["per_role"]["melody"]["rhythm_jsd"] == pytest.approx(expected)
    assert result["scalars"]["rhythm_jsd"] == pytest.approx(expected / 6)
    phase_equivalent = events(dense + [("melody", 60, 16, 1)], bars=2)
    assert metrics(phase_equivalent, gt)["scalars"]["rhythm_jsd"] == 0


def test_chroma_uses_activity_weights_and_excludes_explicit_percussion_roles():
    gt = events(
        [("melody", 60, 0, 8), ("melody", 64, 8, 2), ("drums", 36, 0, 16)], bars=2
    )
    pred = events(
        [("melody", 72, 0, 8), ("melody", 76, 8, 2), ("drums", 38, 0, 16)], bars=2
    )
    result = metrics(pred, gt)
    counts = np.asarray(result["arrays"]["bar_chroma_counts_gt"])
    assert counts[0, 0] == 8 and counts[0, 4] == 2 and counts.sum() == 10
    assert (
        result["scalars"]["chroma_jsd"] == 0
    )  # Octave-invariant, drum change excluded.
    including_drums = objective_metrics(
        pred, gt, role_names=ROLES, harmonic_roles=ROLES
    )
    assert including_drums["scalars"]["chroma_jsd"] > 0


def test_chroma_bars_are_equal_weight_including_silence():
    gt = events([("melody", 60, 0, 16), ("melody", 60, 16, 1)], bars=2)
    pred = events([("melody", 60, 0, 16), ("melody", 62, 16, 1)], bars=2)
    result = metrics(pred, gt)
    expected = independent_jsd(np.eye(12)[2], np.eye(12)[0])
    assert result["scalars"]["chroma_jsd"] == pytest.approx(expected / 2)
    assert result["arrays"]["chroma_jsd_per_bar"] == pytest.approx([0, expected])


def test_role_matrix_is_only_pitch_jsd_with_zero_diagonal_and_gt_frobenius_denominator():
    gt = events([(role, 60, 0, 8) for role in ROLES])
    pred = events([(role, 72 if role == "melody" else 60, 0, 8) for role in ROLES])
    result = metrics(pred, gt)
    p = np.asarray(result["arrays"]["role_structure_matrix_pred"])
    g = np.asarray(result["arrays"]["role_structure_matrix_gt"])
    pitch_p = np.asarray(result["arrays"]["role_pitch_counts_pred"])
    assert np.array_equal(p, p.T) and np.array_equal(np.diag(p), np.zeros(6))
    assert not g.any()
    for i in range(6):
        for j in range(6):
            assert p[i, j] == pytest.approx(
                0 if i == j else independent_jsd(pitch_p[i], pitch_p[j])
            )
    expected = np.linalg.norm(p - g, "fro") / (np.linalg.norm(g, "fro") + EPSILON)
    assert result["scalars"]["role_structure_error"] == expected
    assert result["scalars"]["role_structure_error"] > 1e8
    assert result["scalars"]["chroma_jsd"] == 0
    assert result["scalars"]["rbde"] == 0
    assert result["scalars"]["rhythm_jsd"] == 0


def test_role_matrix_empty_relationships_remain_maximally_distinct():
    hist = np.zeros((6, 128))
    hist[0, 60] = 4
    matrix = role_structure_matrix(hist)
    assert np.array_equal(matrix[0], [0, 1, 1, 1, 1, 1])
    assert not matrix[1:, 1:].any()


def test_41d_blocks_are_separately_l1_normalized_and_role_onset_not_active_binary():
    sample = events(
        [("melody", 60, 0, 1), ("melody", 62, 2, 1), ("bass", 48, 0, 4)],
        bars=2,
        carry=[("chords", 67, 0, 8)],
    )
    result = metrics(sample, sample)
    f = np.asarray(result["arrays"]["bar_features_pred"])
    raw = np.asarray(result["arrays"]["bar_features_raw_pred"])
    assert f.shape == (2, 41)
    assert raw[0, 28:34].tolist() == [2, 1, 0, 0, 0, 0]
    assert f[0, 28:34].tolist() == [2 / 3, 1 / 3, 0, 0, 0, 0]
    assert raw[0, 34:40].tolist() == [2, 4, 8, 0, 0, 0]
    assert f[0, 34:40] == pytest.approx(np.array([2, 4, 8, 0, 0, 0]) / 14)
    for start, end in ((0, 12), (12, 28), (28, 34), (34, 40), (40, 41)):
        assert f[0, start:end].sum() == pytest.approx(1)
    assert raw[0, 40] == 14 / 16 and f[0, 40] == 1
    assert not f[1].any()
    assert np.array_equal(result["arrays"]["ssm_pred"], [[1, 0], [0, 1]])


def test_ssm_cosine_silence_and_upper_triangle_normalized_error():
    p_features = np.array([[1.0, 0], [0, 1], [1, 1], [0, 0], [0, 0]])
    g_features = np.array([[1.0, 0], [1, 1], [1, 0], [0, 0], [0, 0]])
    p, g = self_similarity(p_features), self_similarity(g_features)
    assert p[0, 2] == pytest.approx(1 / np.sqrt(2))
    assert p[3, 4] == 1 and p[0, 3] == 0
    assert np.array_equal(np.diag(p), np.ones(5))
    upper = np.triu_indices(5, k=1)
    result = structure_comparison(p, g)
    assert result["tsse"] == np.linalg.norm((p - g)[upper]) / (
        np.linalg.norm(g[upper]) + EPSILON
    )
    assert result["ssc"] == pytest.approx(np.corrcoef(p[upper], g[upper])[0, 1])
    assert result["ssm_upper_pair_count"] == 10
    # Neither the diagonal nor the lower triangle is counted in this formula.
    p2 = p.copy()
    p2[np.tril_indices(5)] += 100
    assert structure_comparison(p2, g) == result


def test_tsse_zero_gt_norm_is_not_clipped_and_ssc_constant_is_undefined():
    result = structure_comparison(np.ones((3, 3)), np.eye(3))
    assert result["tsse"] == np.sqrt(3) / EPSILON
    assert result["ssc"] is None and result["ssc_valid"] == 0
    assert result["ssc_gt_constant"] == 1


def test_single_bar_has_no_upper_pairs_and_no_tsse_or_ssc():
    result = metrics(events([("melody", 60, 0, 3)], bars=1), events(bars=1))
    assert result["scalars"]["tsse"] is None and result["scalars"]["tsse_valid"] == 0
    assert result["scalars"]["ssc"] is None and result["scalars"]["ssc_valid"] == 0
    assert result["scalars"]["ssm_upper_pair_count"] == 0
    json.dumps(result, allow_nan=False)


def test_input_validation_and_explicit_mapping():
    sample = events()
    with pytest.raises(ValueError, match="canonical schema"):
        objective_metrics(
            sample, sample, role_names=tuple(reversed(ROLES)), harmonic_roles=HARMONIC
        )
    for value in (-1, 0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="positive"):
            metrics(sample, sample, epsilon=value)
    with pytest.raises(ValueError, match="16 grid"):
        metrics(sample, sample, steps_per_bar=8)
    with pytest.raises(ValueError, match="unique"):
        objective_metrics(
            sample, sample, role_names=ROLES, harmonic_roles=["bass", "bass"]
        )
    with pytest.raises(ValueError, match="sequence"):
        objective_metrics(sample, sample, role_names=ROLES, harmonic_roles="bass")
    malformed = extract_events(np.zeros((6, 17, 128, 3)), prediction=True)
    with pytest.raises(ValueError, match="complete bars"):
        metrics(malformed, malformed)
    with pytest.raises(ValueError, match="nonnegative"):
        histogram_jsd([1, -1], [1, 0])
    with pytest.raises(ValueError, match="dimensions"):
        histogram_jsd([1], [1, 0])
