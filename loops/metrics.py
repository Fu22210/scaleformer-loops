"""Evaluate every pass on the same timeline. Arrays have shape [windows, steps, channels]."""

import numpy as np


def interpolate(prediction, horizon):
    """NumPy equivalent of torch's linear interpolation with align_corners=False."""
    n = prediction.shape[1]
    if n == horizon:
        return prediction
    centers = (np.arange(horizon) + 0.5) * n / horizon - 0.5
    position = np.clip(centers, 0, n - 1)
    left = np.floor(position).astype(int)
    right = np.minimum(left + 1, n - 1)
    weight = (position - left).astype(prediction.dtype)[None, :, None]
    return (1 - weight) * prediction[:, left] + weight * prediction[:, right]


def scores(error):
    return {
        "mse": np.square(error).mean(dtype=np.float64),
        "mae": np.abs(error).mean(dtype=np.float64),
    }


def pass_scores(predictions, target):
    """Count windows with a strict MSE improvement over the previous pass."""
    previous = None
    for depth, (scale, forecast) in enumerate(predictions.items(), 1):
        error = interpolate(forecast, target.shape[1]) - target
        window_mse = np.square(error).mean(axis=(1, 2))
        improved = None if previous is None else int((window_mse < previous).sum())
        yield dict(depth=depth, scale=scale, **scores(error), improved=improved)
        previous = window_mse


def pair_mean(x):
    return (x[:, ::2] + x[:, 1::2]) / 2


def anchor(fine, coarse):
    """Preserve each pair's coarse mean while keeping the final within-pair differences."""
    correction = coarse - pair_mean(fine)
    return fine + np.repeat(correction, 2, axis=1)


def decomposition(predictions, target):
    """Separate the last pass's change in MSE into a level and a detail component."""
    coarse, fine = predictions[2].astype(float), predictions[1].astype(float)
    alternatives = {
        "linear": interpolate(coarse, target.shape[1]),
        "repeat": np.repeat(coarse, 2, axis=1),
        "full": fine,
        "anchored": anchor(fine, coarse),
    }
    for method, forecast in alternatives.items():
        error = forecast - target
        level = pair_mean(error)
        detail = error - np.repeat(level, 2, axis=1)
        level_mse, detail_mse = np.mean(level**2), np.mean(detail**2)
        metrics = scores(error)
        np.testing.assert_allclose(metrics["mse"], level_mse + detail_mse, atol=1e-10)
        yield dict(method=method, **metrics, level_mse=level_mse, detail_mse=detail_mse)


def profiles(predictions, target, channels):
    """Group final and penultimate errors by variable and by horizon quarter."""
    for scale in (2, 1):
        if scale not in predictions:
            continue
        error = interpolate(predictions[scale], target.shape[1]) - target
        for channel, name in enumerate(channels):
            yield dict(scale=scale, axis="channel", segment=name, **scores(error[:, :, channel]))
        for i, block in enumerate(np.split(error, 4, axis=1), 1):
            yield dict(scale=scale, axis="quarter", segment=f"Q{i}", **scores(block))
