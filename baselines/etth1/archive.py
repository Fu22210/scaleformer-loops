"""Add or verify ETTh1 forecasts in a project ZIP without including raw observations."""

import argparse
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from schemes import PARTIAL
from transfer_report import score_forecasts, training

ROOT = Path(__file__).resolve().parent


def members(runs):
    for record in runs.itertuples():
        tag = f"{record.name}_{record.seed}"
        yield f"etth1/{record.steps}/{tag}.npz", tag, record


def append(path, runs, short, long, partial, probes):
    """Keep predictions and training curves. The source extracts stay local."""
    with ZipFile(path, "a") as archive:
        if any(name.startswith("etth1/") for name in archive.namelist()):
            raise ValueError("This archive already contains ETTh1 predictions.")
        for name, tag, run in members(runs):
            folder = partial if run.name in PARTIAL else short if run.steps == 600 else long
            with np.load(folder / tag / "predictions.npz", allow_pickle=False) as arrays:
                data = {k: arrays[k] for k in arrays.files if k not in ("y", "dates")}
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **data)
            archive.writestr(name, buffer.getvalue())
            future = Path("future") / str(run.steps) / f"{tag}.npz"
            archive.write(probes / future, Path("etth1") / future)


def verify(path, tables, runs):
    frame = pd.read_csv(ROOT / "data/ETTh1-OT.csv")
    truth = frame.OT.to_numpy(dtype=np.float32)[-2880:].reshape(-1, 24)
    with ZipFile(path) as archive:
        for name, _, run in members(runs):
            with np.load(io.BytesIO(archive.read(name)), allow_pickle=False) as data:
                forecast = data["step_1" if run.name == "direct" else "step_4"]
                error = forecast - truth
                np.testing.assert_allclose(
                    [np.mean(error**2), np.abs(error).mean()], [run.mse, run.mae], rtol=2e-6
                )
                np.testing.assert_equal(len(data["train_loss"]), run.steps)
                np.testing.assert_equal(
                    int(data["checks"][data["checks"][:, 2].argmin(), 0]), run.best_step
                )
        daily = score_forecasts(archive, runs)
        if (tables / "future-daily.csv.gz").is_file():
            saved = pd.read_csv(tables / "future-daily.csv.gz", parse_dates=["date"])
            pd.testing.assert_frame_equal(daily, saved, check_dtype=False, atol=1e-8, rtol=1e-7)
    print(f"Verified {len(runs)} ETTh1 models and {len(daily)} model-days on new dates.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--append", nargs=4, type=Path, metavar=("SHORT", "LONG", "PARTIAL", "PROBES")
    )
    parser.add_argument("--tables", type=Path, default=ROOT / "tables")
    args = parser.parse_args()
    runs = training(args.tables)
    if args.append:
        append(args.archive, runs, *args.append)
    verify(args.archive, args.tables, runs)
