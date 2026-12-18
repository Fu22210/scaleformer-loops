"""Validate completed jobs and export portable metrics or a separate archive of predictions."""

import argparse
import gzip
import io
import re
from contextlib import nullcontext
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from .data import series, targets
from .metrics import decomposition, interpolate, pass_scores, profiles, scores

CONFIG = ["study", "dataset", "model", "loss", "horizon", "variant"]
KEY = CONFIG + ["seed", "repeat"]
EPOCH = re.compile(
    r"Epoch: (\d+), Steps: (\d+) \| Train Loss: (\S+) Vali Loss: (\S+) Test Loss: (\S+)"
)


def csv_text(frame):
    return frame.to_csv(index=False, float_format="%.12g", lineterminator="\n")


def index_jobs(roots):
    """Match a metrics file to its training trace. Never export logs or host identifiers."""
    runs, history = [], []
    for root in roots:
        for config in sorted(root.rglob("config.tsv")):
            folder = config.parent
            if not (folder / "DONE").is_file():
                continue
            _, ds, model, loss, h, variant, count = config.read_text().split()
            match = re.match(r"seed-(\d+)-", folder.name)
            study = "paired" if match else "main"
            seed = int(match[1]) if match else 2022
            log = (folder / "train.log").read_text(errors="replace")
            devices = set(re.findall(r"^Use (CPU|GPU)\b", log, re.MULTILINE))
            if len(devices) != 1:
                raise ValueError(f"Missing or conflicting device information for {folder.name}")
            device = devices.pop().lower()
            params = re.findall(r"NUMBER OF PARAMETERS IN MODEL: .*?: (\d+)", log)
            parts = log.split(">>>>>>>start training : ")[1:]
            metrics = sorted(folder.glob("results/*/metrics.npy"))
            if not params or len(metrics) != int(count) or len(parts) != int(count):
                raise ValueError(f"Incomplete series {folder.name}")
            for file in metrics:
                repeat = int(file.parent.name.split("_")[-1])
                key = dict(
                    study=study,
                    dataset=ds,
                    model=model,
                    loss=loss,
                    horizon=int(h),
                    variant=variant,
                    seed=seed,
                    repeat=repeat,
                )
                mae, mse = np.load(file, allow_pickle=False)[:2]
                epochs = EPOCH.findall(parts[repeat])
                if not epochs:
                    raise ValueError(f"No training history for {file}")
                best_epoch = 1 + np.argmin([float(row[3]) for row in epochs])
                runs.append(
                    dict(
                        **key,
                        device=device,
                        parameters=int(params[0]),
                        mse=float(mse),
                        mae=float(mae),
                        epochs=len(epochs),
                        best_epoch=best_epoch,
                        path=file.with_name("forecasts.npz"),
                    )
                )
                for epoch, steps, train, val, test in epochs:
                    history.append(
                        dict(
                            **key,
                            epoch=int(epoch),
                            steps=int(steps),
                            train_loss=float(train),
                            val_loss=float(val),
                            test_loss=float(test),
                        )
                    )
    if not runs:
        raise ValueError("No complete runs found. A finished series has a DONE file.")
    runs = pd.DataFrame(runs).sort_values(KEY)
    if runs.duplicated(KEY).any():
        raise ValueError("Duplicate training runs. Collect different reruns in separate folders.")
    return runs, pd.DataFrame(history).sort_values(KEY + ["epoch"])


def filename(row):
    return "predictions/" + "-".join(str(row[k]) for k in KEY) + ".npz"


def read_predictions(file, row, target):
    """Archives omit redundant target and s1 copies. Reconstruct truth from the public CSV."""
    levels = [8, 4, 2, 1] if row.dataset == "ili" else [16, 8, 4, 2, 1]
    if not row.model.endswith("MS"):
        levels = [1]
    with np.load(file, allow_pickle=False) as data:
        if "y" in data:
            np.testing.assert_allclose(data["y"], target, atol=2e-6, rtol=1e-6)
        outputs = {s: data[f"s{s}"] for s in levels if s > 1}
        outputs[1] = data["pred"]
        if "s1" in data:
            np.testing.assert_array_equal(outputs[1], data["s1"])
    for scale, values in outputs.items():
        if values.shape != target[:, ::scale].shape or not np.isfinite(values).all():
            raise ValueError(f"Bad forecast at scale {scale} in {filename(row)}")
    metric = scores(outputs[1] - target)
    np.testing.assert_allclose([metric["mae"], metric["mse"]], [row.mae, row.mse], rtol=3e-6)
    return outputs


def pack_predictions(archive, row, forecasts):
    arrays = {f"s{k}": v for k, v in forecasts.items() if k != 1}
    buffer = io.BytesIO()
    np.savez_compressed(buffer, pred=forecasts[1], **arrays)
    archive.writestr(filename(row), buffer.getvalue())


def collect(runs, history, output, source=None, archive=None):
    """Aggregate one configuration at a time to keep memory independent of grid size."""
    output.mkdir(parents=True, exist_ok=True)
    passes, components, segments, ensembles = [], [], [], []
    windows = []
    for values, group in runs.groupby(CONFIG, sort=True):
        setting = dict(zip(CONFIG, values))
        dataset = setting["dataset"]
        target = targets(dataset, setting["horizon"])
        channels = series(dataset)[3]
        mean_prediction = np.zeros_like(target, dtype=float)
        for index, row in group.iterrows():
            file = io.BytesIO(source.read(filename(row))) if source else row.path
            preds = read_predictions(file, row, target)
            if archive:
                pack_predictions(archive, row, preds)
            runs.loc[index, "windows"] = len(target)
            mean_prediction += preds[1] / len(group)
            key = row[KEY].to_dict()
            passes.extend({**key, **item} for item in pass_scores(preds, target))
            if 2 in preds:
                prior = interpolate(preds[2], target.shape[1])
                windows.append(
                    pd.DataFrame(
                        {
                            **key,
                            "origin": np.arange(len(target)),
                            "previous": np.square(prior - target).mean((1, 2)),
                            "final": np.square(preds[1] - target).mean((1, 2)),
                        }
                    )
                )
                components.extend({**key, **item} for item in decomposition(preds, target))
            segments.extend({**key, **item} for item in profiles(preds, target, channels))
        ensembles.append(dict(**setting, n=len(group), **scores(mean_prediction - target)))

    runs = runs.drop(columns="path", errors="ignore")
    runs["windows"] = runs.windows.astype(int)
    tables = {
        "runs": runs,
        "epochs": history,
        "passes": pd.DataFrame(passes),
        "components": pd.DataFrame(
            components, columns=KEY + ["method", "mse", "mae", "level_mse", "detail_mse"]
        ),
        "profiles": pd.DataFrame(segments),
        "ensemble": pd.DataFrame(ensembles),
    }
    for name, table in tables.items():
        content = csv_text(table)
        (output / f"{name}.csv").write_text(content)
        if archive and name in ("runs", "epochs"):
            archive.writestr(f"{name}.csv", content, compress_type=ZIP_DEFLATED)
    if windows:
        content = csv_text(pd.concat(windows, ignore_index=True)).encode()
        (output / "windows.csv.gz").write_bytes(gzip.compress(content, mtime=0))
    print(f"Verified {len(runs)} forecasts and {len(passes)} individual outputs in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument(
        "--runs", type=Path, nargs="+", help="One or more directories with completed jobs."
    )
    sources.add_argument(
        "--archive", type=Path, help="Re-score a forecast ZIP without extracting it."
    )
    parser.add_argument("--pack", type=Path, help="Write predictions without raw observations.")
    parser.add_argument("--out", type=Path, default=Path("scratch/evidence"))
    args = parser.parse_args()
    if args.archive:
        if args.pack:
            parser.error("Choose either --archive or --pack.")
        with ZipFile(args.archive) as source:
            runs = pd.read_csv(source.open("runs.csv"))
            history = pd.read_csv(source.open("epochs.csv"))
            collect(runs, history, args.out, source=source)
    else:
        runs, history = index_jobs(args.runs)
        with ZipFile(args.pack, "x") if args.pack else nullcontext() as archive:
            collect(runs, history, args.out, archive=archive)


if __name__ == "__main__":
    main()
