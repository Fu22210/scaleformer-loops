"""Direct ridge and naive forecasts with the same test origins as the neural models."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .collect import csv_text
from .data import CONTEXT, HORIZONS, series, targets
from .metrics import scores


def windows(values, start, end, history, horizon):
    origins = np.arange(start, end - horizon + 1)
    x = values[origins[:, None] + np.arange(-history, 0)]
    y = values[origins[:, None] + np.arange(horizon)]
    return x, y


def ridge(train, validation, history):
    """Fit one linear map per channel and choose a shared penalty on validation."""
    x, y = train
    vx, vy = validation
    x_mean, y_mean = x.mean(0), y.mean(0)
    design = (x - x_mean).transpose(2, 0, 1)
    response = (y - y_mean).transpose(2, 0, 1)
    gram = design.swapaxes(1, 2) @ design
    rhs = design.swapaxes(1, 2) @ response

    def predict(data, weights):
        return np.einsum("nlc,clh->nhc", data - x_mean, weights, optimize=True) + y_mean

    candidates = []
    for alpha in (0.01, 1.0, 100.0, 10000.0):
        weights = np.linalg.solve(gram + alpha * np.eye(x.shape[1]), rhs)
        val_mse = np.mean((predict(vx, weights) - vy) ** 2)
        candidates.append((val_mse, alpha, weights))
    val_mse, alpha, weights = min(candidates, key=lambda row: row[0])
    return predict(history, weights), alpha, val_mse


def evaluate(dataset, horizon):
    z, train_end, test_start, _ = series(dataset)
    context = CONTEXT[dataset]
    train = windows(z, context, train_end, context, horizon)
    validation = windows(z, train_end, test_start, context, horizon)
    test_x, test_y = windows(z, test_start, len(z), context, horizon)
    y = targets(dataset, horizon)
    x, truth = test_x[: len(y)], test_y[: len(y)]
    np.testing.assert_allclose(truth, y, atol=2e-6)
    key = dict(dataset=dataset, horizon=horizon, windows=len(y))
    yield dict(**key, method="last", context=1, **scores(x[:, -1:] - truth))
    yield dict(**key, method="mean", context=context, **scores(x.mean(1, keepdims=True) - truth))
    if dataset == "ili":
        # Reuse the same 52 known weeks even for the 64-week horizon.
        origins = np.arange(test_start, test_start + len(y))[:, None]
        season = z[origins - 52 + np.arange(horizon) % 52]
        yield dict(**key, method="season52", context=52, **scores(season - truth))
    pred, alpha, val_mse = ridge(train, validation, x)
    yield dict(
        **key, method="ridge", context=context, **scores(pred - truth), alpha=alpha, val_mse=val_mse
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("scratch/baselines.csv"))
    args = cli.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(row for ds, hs in HORIZONS.items() for h in hs for row in evaluate(ds, h))
    args.out.write_text(csv_text(table))
    print(table.round(4).to_string(index=False))
