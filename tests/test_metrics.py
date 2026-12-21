import math

import numpy as np
import pytest

from strokeprint.calibrate import bootstrap_threshold
from strokeprint.evaluate import group_weights
from strokeprint.metrics import (
    acceptance,
    bootstrap,
    eer,
    three_outcomes,
    threshold_at_far,
    weighted_quantile,
)


def phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def test_eer_hand_computed():
    rate, threshold = eer(np.array([0.2, 0.6, 0.9]), np.array([0.1, 0.5, 0.7]))
    assert rate == pytest.approx(1 / 3)
    assert threshold == 0.6


def test_eer_separated_scores_is_zero():
    rng = np.random.default_rng(0)
    genuine, forgery = rng.uniform(1, 2, 500), rng.uniform(-1, 0, 500)
    rate, threshold = eer(genuine, forgery)
    assert rate == 0
    assert forgery.max() < threshold <= genuine.min()


def test_eer_identical_scores_is_half():
    scores = np.random.default_rng(0).normal(size=1000)
    assert eer(scores, scores.copy())[0] == pytest.approx(0.5)


@pytest.mark.parametrize("d", [1.0, 2.0])
def test_eer_gaussian_matches_theory(d):
    rng = np.random.default_rng(0)
    genuine, forgery = rng.normal(d, 1, 100_000), rng.normal(0, 1, 100_000)
    rate, threshold = eer(genuine, forgery)
    assert rate == pytest.approx(phi(-d / 2), abs=0.005)
    assert threshold == pytest.approx(d / 2, abs=0.02)


@pytest.mark.parametrize("far", [0.1, 0.01, 0.001, 0.0])
def test_threshold_at_far_is_lowest_passing(far):
    forgery = np.round(np.random.default_rng(0).normal(size=2000), 2)
    threshold = threshold_at_far(forgery, far)
    distinct = np.unique(forgery)
    assert acceptance(forgery, threshold) <= far
    assert acceptance(forgery, distinct[distinct < threshold].max()) > far


@pytest.mark.parametrize("far", [0.1, 0.05, 0.03, 0.01])
def test_weighted_threshold_counts_datasets_equally(far):
    rng = np.random.default_rng(0)
    small, large = rng.normal(0, 1, 100), rng.normal(0.5, 1, 300)
    weights = np.concatenate([np.full(100, 1 / 100), np.full(300, 1 / 300)])
    weighted = threshold_at_far(np.concatenate([small, large]), far, weights)
    resampled = threshold_at_far(np.concatenate([np.tile(small, 3), large]), far)
    assert weighted == resampled


def test_three_outcomes_shares_sum_to_one():
    scores = np.random.default_rng(0).normal(size=1000)
    shares = three_outcomes(scores, t_accept=0.5, t_reject=-0.5)
    assert sum(shares.values()) == pytest.approx(1)
    assert shares["same"] == np.mean(scores >= 0.5)
    assert shares["different"] == np.mean(scores < -0.5)


def test_three_outcomes_refuses_crossed_thresholds():
    scores = np.random.default_rng(0).normal(size=1000)
    with pytest.raises(ValueError):
        three_outcomes(scores, t_accept=-0.5, t_reject=0.5)


def simulate_writers(rng, n_writers, rows_per_writer, writer_share):
    """Rows with unit variance, of which writer_share comes from an effect shared by the writer."""
    writer_ids = np.repeat(np.arange(n_writers), rows_per_writer)
    writer_effect = rng.normal(0, math.sqrt(writer_share), n_writers)[writer_ids]
    row_noise = rng.normal(0, math.sqrt(1 - writer_share), len(writer_ids))
    return writer_ids, writer_effect + row_noise


def mean_of(values):
    return lambda rows: values[rows].mean()


def test_bootstrap_interval_covers_true_mean():
    covered = 0
    for seed in range(200):
        writer_ids, values = simulate_writers(np.random.default_rng(seed), 40, 5, 0.5)
        _, low, high = bootstrap(writer_ids, mean_of(values), n=500, seed=seed)
        covered += low <= 0 <= high
    assert covered / 200 >= 0.88


def test_bootstrap_interval_wider_for_correlated_rows():
    rng = np.random.default_rng(0)
    widths = {}
    for writer_share in (0.0, 0.8):
        writer_ids, values = simulate_writers(rng, 50, 10, writer_share)
        _, low, high = bootstrap(writer_ids, mean_of(values))
        widths[writer_share] = high - low
    assert widths[0.8] > 2 * widths[0.0]


def test_trial_scores_exclude_references_and_match_app():
    from strokeprint.evaluate import score_trials
    from strokeprint.verify import scores

    rng = np.random.default_rng(0)
    e = rng.normal(size=(5, 16))
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    trials = {
        "x/1": {"references": [[4, 1, 2]], "genuine": [0, 1, 2, 4], "skilled": [3], "random": []}
    }
    table = score_trials({i: e[i] for i in range(5)}, trials)
    assert list(table["kind"]) == ["genuine", "skilled"]
    for row, query in enumerate([0, 3]):
        assert table["score"][row] == pytest.approx(scores(e[[4, 1, 2]], e[query]))


def test_weighted_quantile_counts_each_value_by_its_weight():
    values = np.array([4.0, 1.0, 3.0, 2.0])
    assert weighted_quantile(values, np.ones(4), 0.5) == 2.0
    assert weighted_quantile(values, np.ones(4), 0.51) == 3.0
    # Sorted values 1, 2, 3, 4 carry weights 1, 7, 1, 1: the value 2 holds 70% of the weight.
    weights = np.array([1.0, 1.0, 1.0, 7.0])
    assert weighted_quantile(values, weights, 0.5) == 2.0
    assert weighted_quantile(values, weights, 0.85) == 3.0


def test_t_reject_leaves_at_most_the_target_share_of_genuine_scores_below_it():
    # As calibrate.py uses it: the 2% weighted quantile of genuine scores, datasets weighted
    # equally, so no more than 2% of the weight lies strictly below the threshold.
    rng = np.random.default_rng(0)
    scores = np.concatenate([rng.normal(0.5, 0.1, 900), rng.normal(0.3, 0.1, 100)])
    groups = np.array(["a"] * 900 + ["b"] * 100)
    weights = group_weights(groups)
    threshold = weighted_quantile(scores, weights, 0.02)
    assert np.sum(weights[scores < threshold]) / weights.sum() <= 0.02
    assert np.sum(weights[scores <= threshold]) / weights.sum() >= 0.02


def test_bootstrap_threshold_equals_the_plain_threshold_when_writers_do_not_differ():
    # Every writer has the same skilled scores, so every resample accepts the same share.
    scores = np.tile(np.linspace(0, 1, 101), 20)
    writers = np.repeat(np.arange(20), 101)
    groups = np.full(len(scores), "a")
    assert bootstrap_threshold(scores, writers, groups, 0.05) == threshold_at_far(scores, 0.05)


def test_bootstrap_threshold_adds_a_margin_when_one_writer_is_easy_to_forge():
    rng = np.random.default_rng(0)
    scores = np.concatenate([rng.normal(0.2, 0.1, (19, 50)).ravel(), rng.normal(0.6, 0.1, 50)])
    writers = np.repeat(np.arange(20), 50)
    groups = np.full(len(scores), "a")
    plain = threshold_at_far(scores, 0.02)
    assert bootstrap_threshold(scores, writers, groups, 0.02) > plain


def test_evaluation_refuses_to_overwrite_test_results(tmp_path, monkeypatch):
    import sys

    from strokeprint import evaluate

    report = tmp_path / "evaluation.json"
    report.write_text("{}")
    monkeypatch.setattr(sys, "argv", ["evaluate", "--bundle", str(tmp_path)])
    with pytest.raises(SystemExit):
        evaluate.main()
    assert report.read_text() == "{}"


def test_reference_filter_rejects_copies_and_outliers():
    from strokeprint.evaluate import reference_filter

    table = {"min_pair": np.array([0.2, 0.4, 0.4]), "max_pair": np.array([0.8, 0.99, 0.9])}
    settings = {"agreement_limit": 0.4, "copy_limit": 0.9}
    assert reference_filter(table, settings).tolist() == [False, False, True]


def test_rates_use_only_accepted_reference_sets_but_eer_uses_all_draws():
    from strokeprint.evaluate import summarize

    table = {
        "score": np.array([0.5, 0.2, 0.1, 0.0, 0.7, 0.1]),
        "one_reference": np.array([0.5, 0.2, 0.1, 0.0, 0.7, 0.1]),
        "writer": np.repeat(["a", "b"], 3),
        "triple": np.repeat(["a:0", "b:0"], 3),
        "min_pair": np.repeat([0.5, 0.1], 3),
        "max_pair": np.full(6, 0.8),
        "kind": np.tile(["genuine", "skilled", "random"], 2),
    }
    settings = {
        "thresholds": {"t_reject": 0.15, "t_accept": 0.4},
        "agreement_limit": 0.3,
        "copy_limit": 0.99,
    }
    summary = summarize(table, settings)
    assert summary["passing"] == 1
    assert summary["genuine"]["same"] == 1
    assert summary["skilled"]["not_sure"] == 1
    assert summary["eer_skilled"] == 0.5
