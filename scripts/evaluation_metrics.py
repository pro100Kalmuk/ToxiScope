import numpy as np


def expected_calibration_error(expected, scores, bin_count=10):
    expected = np.asarray(expected)
    scores = np.asarray(scores, dtype=float)
    if (
        expected.ndim != 1
        or scores.ndim != 1
        or not len(expected)
        or len(expected) != len(scores)
    ):
        raise ValueError('Expected labels and scores must be non-empty and aligned.')
    if not np.isin(expected, [0, 1]).all():
        raise ValueError('Expected labels must be binary.')
    expected = expected.astype(int)
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError('Scores must be finite probabilities between 0 and 1.')
    if (
        isinstance(bin_count, bool)
        or not isinstance(bin_count, int)
        or bin_count <= 0
    ):
        raise ValueError('Calibration bin count must be a positive integer.')

    bin_ids = np.minimum((scores * bin_count).astype(int), bin_count - 1)
    weighted_error = 0.0
    for bin_id in range(bin_count):
        selected = bin_ids == bin_id
        if not selected.any():
            continue
        weighted_error += (
            selected.mean()
            * abs(scores[selected].mean() - expected[selected].mean())
        )
    return float(weighted_error)
