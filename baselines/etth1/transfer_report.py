"""Ошибки на следующих 125 днях. Сохранённых таблиц достаточно для пересчёта отчёта."""

import argparse
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from analysis import paired_bootstrap
from schemes import PARTITIONS, choose, model_name

ROOT = Path(__file__).resolve().parent
KEY = ["steps", "name", "seed"]
MODES = ["full", "early", "zero_draft", "new_center", "cut"]
BASELINES = ["last", "yesterday"]


def training(tables):
    files = ("runs.csv", "partial-runs.csv", "long-runs.csv")
    frame = pd.concat([pd.read_csv(tables / file) for file in files], ignore_index=True)
    if (
        frame.duplicated(KEY).any()
        or not frame.groupby(["steps", "seed"]).batches_sha.nunique().eq(1).all()
    ):
        raise ValueError("Runs must have unique identities and matched training batches.")
    return frame


def score_forecasts(source, runs):
    """Пересчитываем ошибку каждого дня по 24 фактическим часам."""
    past = pd.read_csv(ROOT / "data/ETTh1-OT.csv")
    next_days = pd.read_csv(ROOT / "data/ETTh1-future.csv", parse_dates=["date"])
    truth = next_days.OT.to_numpy(dtype=float).reshape(125, 24)
    previous = np.vstack([past.OT.to_numpy()[-24:], truth[:-1]])
    controls = {"last": previous[:, -1:], "yesterday": previous}
    frames = []
    for row in runs.itertuples():
        filename = f"future/{row.steps}/{row.name}_{row.seed}.npz"
        file = (
            io.BytesIO(source.read("etth1/" + filename))
            if isinstance(source, ZipFile)
            else source / filename
        )
        with np.load(file, allow_pickle=False) as data:
            val = data["validation"]
            np.testing.assert_allclose(val[-1], row.best_val, atol=2e-6)
            day = pd.DataFrame(
                {
                    "date": next_days.date.iloc[::24].to_numpy(),
                    "steps": row.steps,
                    "name": row.name,
                    "seed": row.seed,
                    "depth": int(val.argmin()) + 1,
                }
            )
            for mode in MODES + BASELINES:
                prediction = controls[mode] if mode in controls else data[mode]
                if mode in MODES and prediction.shape != truth.shape:
                    raise ValueError(f"{filename} {mode} has incorrect dimensions")
                day[mode] = np.abs(prediction - truth).mean(axis=1)
            if day.depth.iloc[0] == len(val):
                np.testing.assert_allclose(data["full"], data["early"], atol=1e-5)
            if row.name in ("direct", "no_feedback"):
                for mode in ("zero_draft", "new_center", "cut"):
                    np.testing.assert_allclose(data[mode], data["full"], atol=1e-5)
            frames.append(day)
    return pd.concat(frames, ignore_index=True)


def paired_effects(daily, winner):
    """Отрицательная разница означает меньшую MAE у первого варианта."""

    def errors(steps, name, mode):
        group = daily[(daily.steps == steps) & (daily.name == name)]
        return group.pivot(index="seed", columns="date", values=mode).sort_index()

    contrasts = []
    for other, mode in (
        ("shared", "full"),
        ("untied", "full"),
        ("direct", "full"),
        ("direct", "last"),
    ):
        contrasts.append((600, winner, "full", other, mode))
    for steps in (600, 1800):
        for mode in MODES[1:]:
            contrasts.append((steps, "shared", mode, "shared", "full"))

    gaps = []
    for steps, left, a, right, b in contrasts:
        gap = errors(steps, left, a) - errors(steps, right, b)
        if gap.shape != (8, 125) or gap.isna().any().any():
            raise ValueError("Incomplete paired predictions")
        gaps.append(gap.to_numpy())
    gaps = np.stack(gaps)
    frame = pd.DataFrame(contrasts, columns=["steps", "model", "mode", "reference", "ref_mode"])
    frame["delta"] = gaps.mean((1, 2))
    frame["wins"] = (gaps.mean(2) < 0).sum(axis=1)
    frame[["low", "high"]] = paired_bootstrap(gaps)
    return frame


def build(runs, daily):
    if daily.duplicated(KEY + ["date"]).any() or not daily.groupby(KEY).size().eq(125).all():
        raise ValueError("Expected 125 distinct dates per model")
    metrics = ["depth"] + MODES + BASELINES
    if not np.isfinite(daily[metrics]).all().all():
        raise ValueError("Non-finite score")
    by_seed = daily.groupby(KEY)[metrics].mean().reset_index()
    merged = runs.merge(by_seed, on=KEY, how="outer", validate="1:1", indicator=True)
    if not merged["_merge"].eq("both").all():
        raise ValueError("Each training must have exactly one follow-up evaluation")
    summary = merged.groupby(["steps", "name"])[["best_val", "mae"] + metrics].mean()
    summary["full_sd"] = merged.groupby(["steps", "name"]).full.std()
    summary = summary.reset_index().rename(columns={"best_val": "validation", "mae": "test"})
    selection = choose(runs[runs.steps == 600])
    winner = selection.name.iloc[0]
    patterns = {model_name(p): p for p in PARTITIONS}
    grid = summary[(summary.steps == 600) & summary.name.isin(patterns)].copy()
    grid["pattern"] = grid.name.map(patterns)
    grid["blocks"] = grid.pattern.map(lambda item: len(set(item)))
    grid["parameters"] = grid.name.map(runs.groupby("name").n_params.first())
    grid["chosen_for_size"] = grid.name.isin(selection.name)
    grid["chosen_overall"] = grid.name == winner
    yield "partitions", grid.sort_values(["blocks", "pattern"]).reset_index(drop=True)
    yield "future-summary", summary
    yield "future-contrasts", paired_effects(daily, winner)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    source_args = cli.add_mutually_exclusive_group()
    source_args.add_argument("--archive", type=Path)
    source_args.add_argument("--predictions", type=Path, help="Output folder of transfer.py")
    cli.add_argument("--tables", type=Path, default=ROOT / "tables")
    cli.add_argument("--out", type=Path, default=ROOT / "analysis-output")
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = training(args.tables)
    if args.archive:
        with ZipFile(args.archive) as source:
            daily = score_forecasts(source, runs)
    elif args.predictions:
        daily = score_forecasts(args.predictions, runs)
    else:
        daily = pd.read_csv(args.tables / "future-daily.csv.gz")
    if args.archive or args.predictions:
        daily.to_csv(args.out / "future-daily.csv.gz", index=False, float_format="%.12g")
    for title, table in build(runs, daily):
        table.to_csv(args.out / f"{title}.csv", index=False, float_format="%.12g")
        print(title, len(table))
