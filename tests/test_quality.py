import cv2
import numpy as np
import pytest

from strokeprint import quality
from strokeprint.verify import Verifier

LIMITS = {
    "min_box_long_side_px": 265.0,
    "min_sharpness": 1.35,
    "min_contrast_to_noise": 7.4,
    "max_outline": 0.22,
}
GOOD = {
    "touches_edge": False,
    "outline": 0.05,
    "box_long_side_px": 900,
    "sharpness": 3.0,
    "contrast_to_noise": 20,
}


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({}, None),
        ({"touches_edge": True}, "cut_off"),
        ({"outline": 0.9}, "paper_edge"),
        ({"box_long_side_px": 264}, "too_small"),
        ({"sharpness": 1.3}, "blurry"),
        ({"contrast_to_noise": 7.3}, "faint"),
        # Several problems at once: the one to fix first is named.
        ({"touches_edge": True, "sharpness": 0.5}, "cut_off"),
        ({"outline": 0.9, "contrast_to_noise": 1}, "paper_edge"),
        ({"box_long_side_px": 100, "contrast_to_noise": 1}, "too_small"),
        # A measurement exactly at its limit passes.
        (
            {"box_long_side_px": 265, "sharpness": 1.35, "contrast_to_noise": 7.4, "outline": 0.22},
            None,
        ),
    ],
)
def test_each_photo_problem_is_named(change, problem):
    assert quality.photo_problem(GOOD | change, LIMITS) == problem
    if problem:
        assert "{name}" in quality.MESSAGES[problem]


def triple(sim_01, sim_02, sim_12):
    """Three unit vectors with the given pairwise cosine similarities."""
    gram = np.array([[1, sim_01, sim_02], [sim_01, 1, sim_12], [sim_02, sim_12, 1]])
    return np.linalg.cholesky(gram).astype(np.float32)


def test_three_agreeing_references_pass():
    assert quality.agreement(triple(0.8, 0.7, 0.75), 0.5, 0.95) is None


@pytest.mark.parametrize("outlier", [0, 1, 2])
def test_the_one_reference_that_disagrees_is_named(outlier):
    sims = {pair: 0.1 for pair in [(0, 1), (0, 2), (1, 2)]}
    a, b = [i for i in range(3) if i != outlier]
    sims[(a, b)] = 0.8
    found = quality.agreement(triple(sims[(0, 1)], sims[(0, 2)], sims[(1, 2)]), 0.5, 0.95)
    assert found == ("outlier", [outlier])


def test_no_two_agreeing_references_means_retake_all_three():
    assert quality.agreement(triple(0.2, 0.3, 0.1), 0.5, 0.95) == ("all", [0, 1, 2])


def test_one_pair_below_the_limit_is_enough_to_fail():
    # Reference 2 agrees with 0 but not with 1: it has the lowest mean similarity, and the
    # remaining pair (0, 1) passes, so 2 is named.
    assert quality.agreement(triple(0.9, 0.6, 0.45), 0.5, 0.95) == ("outlier", [2])


def test_two_references_more_alike_than_any_two_signings_are_one_signing_twice():
    # References 0 and 2 are copies; they would otherwise pass the agreement check easily.
    assert quality.agreement(triple(0.8, 0.99, 0.8), 0.5, 0.95) == ("copy", [2])


def test_outline_tells_the_edge_of_a_sheet_from_a_signature():
    sheet = np.zeros((224, 448), np.uint8)
    cv2.rectangle(sheet, (60, 20), (390, 200), 255, 6)
    signature = np.zeros((224, 448), np.uint8)
    cv2.putText(signature, "Amberly", (40, 140), cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 3, 255, 6)
    assert quality.outline(sheet) > 0.95
    assert quality.outline(signature) < 0.3


def unit_vectors(gram):
    return list(np.linalg.cholesky(np.array(gram)).astype(np.float32))


def test_verdict_uses_the_calibrated_rule_beta_and_chosen_operating_point():
    # References agree at 0.6 with each other; the query is 0.70, 0.65 and 0.60 from them.
    *refs, query = unit_vectors(
        [[1, 0.6, 0.6, 0.7], [0.6, 1, 0.6, 0.65], [0.6, 0.6, 1, 0.6], [0.7, 0.65, 0.6, 1]]
    )
    verifier = Verifier.__new__(Verifier)
    verifier.settings = {
        "rule": "mean",
        "beta": 0.5,
        "chosen_far": "0.02",
        "operating_points": {
            "0.01": {"t_accept": 0.9, "t_reject": 0.36},
            "0.02": {"t_accept": 0.4, "t_reject": 0.2},
        },
    }
    # mean 0.65 minus half of the agreement 0.6: 0.35, between t_reject and t_accept at 2%.
    assert verifier.score(refs, query) == pytest.approx(0.35, abs=1e-6)
    assert verifier.verdict(refs, query) == "not_sure"
    # Ignoring beta (0.65) or taking the max rule (0.40) would answer "same"; the 1% point
    # would answer "different".
    verifier.settings["beta"] = 0.0
    assert verifier.verdict(refs, query) == "same"
    verifier.settings |= {"beta": 0.5, "chosen_far": "0.01"}
    assert verifier.verdict(refs, query) == "different"
