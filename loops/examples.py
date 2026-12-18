"""Reconstruct the two ILI examples from the optional forecast archive or a local series."""

import argparse
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .collect import csv_text, filename, index_jobs, read_predictions
from .data import ROOT, sources, targets
from .metrics import interpolate

HORIZON = 24


def examples(runs, archive=None):
    """Select typical, signed changes in channel RMSE within repeat zero."""
    runs = runs.query(
        "dataset=='ili' and horizon==24 and model=='InformerMS' and loss=='adaptive'"
        " and variant=='official' and study=='main'"
    ).sort_values("repeat")
    if runs.empty or runs.repeat.iloc[0] != 0:
        raise ValueError("The ILI-24 InformerMS adaptive reference series is required.")
    raw = pd.read_csv(ROOT / sources()["ili"]["file"])
    channel = raw.iloc[:, 1].to_numpy()
    train = channel[: int(0.7 * len(raw))]
    start = len(raw) - int(0.2 * len(raw))
    truth = targets("ili", HORIZON)
    records = []
    for _, row in runs.iterrows():
        file = io.BytesIO(archive.read(filename(row))) if archive else row.path
        preds = read_predictions(file, row, truth)
        coarse, fine = interpolate(preds[2], HORIZON), preds[1]
        mse3, mse4 = [np.square(p - truth).mean(axis=(1, 2)) for p in (coarse, fine)]
        observed, p3, p4 = [p[:, :, 0] * train.std() + train.mean() for p in (truth, coarse, fine)]
        rmse3, rmse4 = [np.sqrt(np.mean((p - observed) ** 2, axis=1)) for p in (p3, p4)]
        if row["repeat"] == 0:
            samples = observed, p3, p4
            levels = {s: p[:, :, 0] * train.std() + train.mean() for s, p in preds.items()}
        for i in range(len(truth)):
            records.append(
                dict(
                    repeat=row["repeat"],
                    window=i + 1,
                    start=raw.date[start + i][:10],
                    end=raw.date[start + i + HORIZON - 1][:10],
                    mse3=mse3[i],
                    mse4=mse4[i],
                    delta=mse4[i] - mse3[i],
                    rmse3_pct_points=rmse3[i],
                    rmse4_pct_points=rmse4[i],
                    case="",
                )
            )
    table = pd.DataFrame(records)
    change = table.rmse4_pct_points - table.rmse3_pct_points
    for label, sign in [("helps", -1), ("hurts", 1)]:
        candidates = change[(table.repeat == 0) & (sign * table.delta > 0) & (sign * change > 0)]
        if candidates.empty:
            continue
        i = (candidates - candidates.median()).abs().idxmin()
        table.loc[i, "case"] = label
        observed, p3, p4 = samples
        yield (
            "example_" + label,
            pd.DataFrame(
                dict(week=np.arange(1, 25), observed=observed[i], step3=p3[i], step4=p4[i])
            ),
        )
        if label == "helps":
            yield "scales", scale_example(channel[start + i - 32 : start + i], levels, i)
    yield "windows24", table


def scale_example(history, levels, index):
    for_plot = []
    for scale, values in levels.items():
        past = history.reshape(-1, scale).mean(axis=1)
        for part, left, series in (("history", -32, past), ("forecast", 0, values[index])):
            for i, value in enumerate(series):
                for_plot.append(
                    dict(
                        scale=scale,
                        part=part,
                        left=left + scale * i,
                        right=left + scale * (i + 1),
                        value=value,
                    )
                )
    return pd.DataFrame(for_plot)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--runs", type=Path)
    cli.add_argument("--out", type=Path, default=Path("scratch/examples"))
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.archive:
        with ZipFile(args.archive) as zip_file:
            tables = dict(examples(pd.read_csv(zip_file.open("runs.csv")), zip_file))
    else:
        tables = dict(examples(index_jobs([args.runs])[0]))
    for name, frame in tables.items():
        (args.out / f"{name}.csv").write_text(csv_text(frame))
