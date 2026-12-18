"""Simulate delayed feedback on archived forecasts. This is not a timing benchmark."""

import numpy as np
import pandas as pd

from .collect import CONFIG, KEY


def delayed_refinement(previous, final, horizon, interval=4, memory=8):
    """Decide whether to run the final pass at each rolling forecast origin.

    Only every fourth window is guaranteed to have both predictions available.
    Its full error becomes observable H time steps later. Use the last eight such
    audits to estimate whether refinement pays off. No test label is used early.
    """
    if horizon <= 0 or interval <= 0 or memory <= 0 or len(previous) != len(final):
        raise ValueError("Invalid history or policy parameters.")
    refine = np.ones(len(final), dtype=bool)
    for t in range(horizon, len(final)):
        if t % interval == 0:
            continue
        last_audit = (t - horizon) // interval * interval
        start = max(0, last_audit - (memory - 1) * interval)
        available = slice(start, last_audit + 1, interval)
        refine[t] = final[available].mean() <= previous[available].mean()
    return refine


def evaluate(windows):
    records = []
    for key, group in windows.groupby(KEY):
        group = group.sort_values("origin")
        np.testing.assert_array_equal(group.origin, np.arange(len(group)))
        params = dict(zip(KEY, key))
        prev, fine = group.previous.to_numpy(), group.final.to_numpy()
        mask = delayed_refinement(prev, fine, params["horizon"])
        chosen = np.where(mask, fine, prev)
        # Compare with random allocation at the same expected rate of refinement.
        random_mse = fine.mean() * mask.mean() + prev.mean() * (1 - mask.mean())
        records.append(
            dict(
                **params,
                previous=prev.mean(),
                full=fine.mean(),
                replay=chosen.mean(),
                random_expected=random_mse,
                skip_rate=1 - mask.mean(),
                savings_mse=fine.mean() - chosen.mean(),
            )
        )
    by_run = pd.DataFrame(records)
    summary = by_run.groupby(CONFIG).mean(numeric_only=True).drop(columns=["repeat", "seed"])
    return by_run, summary.reset_index()
