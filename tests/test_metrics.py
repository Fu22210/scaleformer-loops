import numpy as np
import pandas as pd
import pytest

from loops import policy
from loops.data import verify
from loops.metrics import anchor, decomposition, interpolate, pair_mean, pass_scores
from loops.report import feedback_gains, matched_weights


def test_interpolate_uses_bin_centers():
    values = np.array([[[0.0], [4.0]]])
    np.testing.assert_array_equal(interpolate(values, 4).ravel(), [0, 1, 3, 4])
    np.testing.assert_array_equal(interpolate(values, 2), values)


def test_ties_do_not_count_as_improvements():
    y = np.zeros((3, 4, 1))
    first = np.ones((3, 2, 1))
    final = np.broadcast_to(np.arange(3)[:, None, None], y.shape)
    rows = list(pass_scores({2: first, 1: final}, y))
    assert rows[0]["improved"] is None
    assert rows[1]["improved"] == 1


def test_pair_decomposition_and_anchoring():
    rng = np.random.default_rng(42)
    coarse = rng.normal(size=(8, 12, 7))
    fine = rng.normal(size=(8, 24, 7))
    adjusted = anchor(fine, coarse)
    np.testing.assert_allclose(pair_mean(adjusted), coarse)
    np.testing.assert_allclose(adjusted[:, 1::2] - adjusted[:, ::2], fine[:, 1::2] - fine[:, ::2])
    for row in decomposition({2: coarse, 1: fine}, rng.normal(size=fine.shape)):
        assert row["level_mse"] + row["detail_mse"] == pytest.approx(row["mse"])


def test_simulation_waits_for_observations_and_only_uses_audits():
    previous = np.zeros(20)
    final = np.ones(20)
    expected = (np.arange(20) < 5) | (np.arange(20) % 4 == 0)
    np.testing.assert_array_equal(policy.delayed_refinement(previous, final, 5), expected)
    # Altering every non-audit observation cannot affect any decision.
    previous[np.arange(20) % 4 != 0] = 100
    np.testing.assert_array_equal(policy.delayed_refinement(previous, final, 5), expected)
    # A change in the audit at t=8 cannot be seen until the decision at t=13.
    previous[8] = 100
    actual = policy.delayed_refinement(previous, final, 5)
    np.testing.assert_array_equal(actual[:13], expected[:13])
    assert not expected[13] and actual[13]


def test_pairs_never_mix_seeds_or_training_protocols():
    frame = pd.DataFrame(
        [
            ["main", 24, 2022, "untied", 3.9],
            ["paired", 24, 7, "official", 3.7],
            ["paired", 24, 17, "untied", 3.8],
            ["paired", 24, 7, "untied", 4.0],
        ],
        columns=["study", "horizon", "seed", "variant", "mse"],
    )
    frame["device"] = "cpu"
    pairs = list(matched_weights(frame))
    assert len(pairs) == 1 and pairs[0]["seed"] == 7
    assert pairs[0]["delta"] == pytest.approx(-0.3)

    frame.loc[3, "device"] = "gpu"
    with pytest.raises(ValueError, match="same device"):
        list(matched_weights(frame))


def test_modified_dataset_is_rejected():
    with pytest.raises(ValueError, match="checksum"):
        verify(b"altered", "bad checksum")


def test_feedback_uses_only_complete_four_way_comparisons():
    pairs = pd.DataFrame(
        [
            [24, 7, "carry", 3.7, 3.8],
            [24, 7, "reset", 4.2, 4.0],
            [24, 17, "carry", 3.6, 3.7],
            [32, 17, "reset", 3.9, 3.8],
        ],
        columns=["horizon", "seed", "feedback", "shared", "separate"],
    )
    gain = feedback_gains(pairs)
    assert gain[["horizon", "seed"]].values.tolist() == [[24, 7]]
    np.testing.assert_allclose(gain[["shared", "separate", "interaction"]], [[0.5, 0.2, 0.3]])
