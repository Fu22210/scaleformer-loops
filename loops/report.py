"""Build the result tables offline from audited, compact per-run evidence."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import cpu, policy
from .collect import CONFIG, KEY, csv_text
from .data import ROOT


def summarize(frame, extra=()):
    grouped = frame.groupby(CONFIG + list(extra))
    return grouped.agg(
        n=("mse", "size"),
        mse=("mse", "mean"),
        mse_sd=("mse", "std"),
        mae=("mae", "mean"),
        mae_sd=("mae", "std"),
    ).reset_index()


def compare_article(summary, passes, paper):
    """Only exact matches qualify. Table 5 scores the penultimate, interpolated output."""
    keys = ["dataset", "horizon", "model", "loss"]
    official = summary.query("study=='main' and variant=='official'")
    earlier = passes.query(
        "study=='main' and variant=='official' and loss=='adaptive' and scale==2"
    ).copy()
    earlier["loss"] = "interpolate"
    measured = pd.concat([official, earlier], ignore_index=True)
    stats = keys + ["n", "mse", "mae", "mse_sd", "mae_sd"]
    df = paper.merge(
        measured[stats], on=keys, how="inner", suffixes=("_paper", "_measured"), validate="m:1"
    )
    for metric in ("mse", "mae"):
        df[f"{metric}_gap"] = df[f"{metric}_measured"] - df[f"{metric}_paper"]
    return df


def final_pass(passes):
    last = passes[passes.scale == 1]
    prev = passes[passes.scale == 2]
    joined = last.merge(prev, on=KEY, suffixes=("_final", "_previous"), validate="1:1")
    joined["delta"] = joined.mse_final - joined.mse_previous
    joined["better"] = joined.delta < 0
    table = (
        joined.groupby(CONFIG)
        .agg(
            n=("delta", "size"),
            previous=("mse_previous", "mean"),
            full=("mse_final", "mean"),
            delta=("delta", "mean"),
            delta_sd=("delta", "std"),
            wins=("better", "sum"),
            improved_windows=("improved_final", "sum"),
            windows=("windows_final", "sum"),
        )
        .reset_index()
    )
    table["improved_fraction"] = table.improved_windows / table.windows
    return table


def matched_weights(runs):
    """Pair only fresh processes with identical seeds, never consecutive main repeats."""
    rows = runs.query("study=='paired'")
    if rows.empty:
        return
    keys = ["horizon", "seed"]
    if (rows.groupby(keys).device.nunique() != 1).any():
        raise ValueError("A matched comparison must use the same device type for every variant")
    by_seed = rows.pivot(index=keys, columns="variant", values="mse")
    for feedback, shared, separate in (
        ("carry", "official", "untied"),
        ("reset", "reset", "untied_reset"),
    ):
        if shared not in by_seed or separate not in by_seed:
            continue
        for (h, seed), row in by_seed[[shared, separate]].dropna().iterrows():
            yield dict(
                horizon=h,
                seed=seed,
                feedback=feedback,
                shared=row[shared],
                separate=row[separate],
                delta=row[shared] - row[separate],
            )


def feedback_gains(pairs):
    """Measure the benefit of passing a draft under each weight-sharing scheme.

    One observation requires all four models at the same horizon and seed.
    A positive interaction means the draft helps more with shared weights.
    """
    keys = ["horizon", "seed"]
    carry = pairs.query("feedback == 'carry'").set_index(keys)
    reset = pairs.query("feedback == 'reset'").set_index(keys)
    columns = ["shared", "separate"]
    gain = (reset[columns] - carry[columns]).dropna()
    gain["interaction"] = gain.shared - gain.separate
    return gain.reset_index()


def build(evidence):
    runs = pd.read_csv(evidence / "runs.csv")
    if runs.duplicated(KEY).any() or not np.isfinite(runs[["mse", "mae"]]).all().all():
        raise ValueError("Duplicate training identities or non-finite error")
    passes = pd.read_csv(evidence / "passes.csv").merge(
        runs[KEY + ["windows"]], on=KEY, validate="m:1"
    )
    end = passes.query("scale==1").set_index(KEY).sort_index()
    ref = runs.set_index(KEY).sort_index()
    pd.testing.assert_index_equal(end.index, ref.index)
    np.testing.assert_allclose(end[["mse", "mae"]], ref[["mse", "mae"]], rtol=3e-6)
    costs = runs.groupby(CONFIG).agg(parameters=("parameters", "first"), epochs=("epochs", "mean"))
    summary = summarize(runs).join(costs, on=CONFIG)
    levels = summarize(passes, ["depth", "scale"])
    yield "summary", summary
    # Quantify variation between the logged test pass and the post-reload forecast.
    epochs = pd.read_csv(evidence / "epochs.csv")
    saved = epochs.loc[epochs.groupby(KEY).val_loss.idxmin()]
    repeated = saved.merge(runs, on=KEY, validate="1:1")
    repeated["absolute_gap"] = (repeated.test_loss - repeated.mse).abs()
    yield (
        "reevaluation",
        repeated.groupby(["study", "dataset", "model"])
        .agg(
            n=("mse", "size"),
            mean_abs_gap=("absolute_gap", "mean"),
            max_abs_gap=("absolute_gap", "max"),
        )
        .reset_index(),
    )
    yield "depth", levels
    yield "last_pass", final_pass(passes)
    yield (
        "paper_comparison",
        compare_article(summary, levels, pd.read_csv(ROOT / "evidence/paper.csv")),
    )

    components = pd.read_csv(evidence / "components.csv")
    if not components.empty:
        decomp = components.groupby(CONFIG + ["method"])[["level_mse", "detail_mse"]].mean()
        yield (
            "decomposition",
            summarize(components, ["method"]).join(decomp, on=CONFIG + ["method"]),
        )
        yield (
            "profiles",
            summarize(pd.read_csv(evidence / "profiles.csv"), ["scale", "axis", "segment"]),
        )
        windows = pd.read_csv(evidence / "windows.csv.gz")
        by_run, simulation = policy.evaluate(windows)
        yield "simulation_runs", by_run
        yield "simulation", simulation

    ensemble = pd.read_csv(evidence / "ensemble.csv")
    single = summary[CONFIG + ["mse", "mae"]].rename(
        columns={"mse": "single_mse", "mae": "single_mae"}
    )
    yield "ensemble", ensemble.merge(single, on=CONFIG, validate="1:1")
    paired = pd.DataFrame(matched_weights(runs))
    if not paired.empty:
        yield "pairs", paired
        yield "feedback_gain", feedback_gains(paired)
        yield (
            "weight_sharing",
            paired.assign(win=paired.delta < 0)
            .groupby(["horizon", "feedback"])
            .agg(
                n=("seed", "size"),
                shared=("shared", "mean"),
                separate=("separate", "mean"),
                delta=("delta", "mean"),
                delta_sd=("delta", "std"),
                wins=("win", "sum"),
            )
            .reset_index(),
        )
    yield from cpu.audit(evidence / "cpu")


def write(evidence, output):
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in build(evidence):
        (output / f"{name}.csv").write_text(csv_text(frame))
        print(f"{name:<22} {len(frame):>5} rows")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence", type=Path, default=ROOT / "evidence")
    cli.add_argument("--out", type=Path, default=ROOT / "results")
    opts = cli.parse_args()
    write(opts.evidence, opts.out)
