"""Download verified time series and construct the authors' chronological test windows."""

import argparse
import csv
import hashlib
import ssl
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

import certifi
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BATCH_SIZE = 32
CONTEXT = {"ili": 32, "exchange": 96}
HORIZONS = {"ili": (24, 32, 48, 64), "exchange": (96,)}
ETT_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv"
ETT_SHA = "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066"
FUTURE_SHA = "2e81e3eabf8f749a7ffe2ed91a824e22743a29f0c9232827f3c8e29e015f8e83"
OT_SHA = "16489d5349b5d46d199b2ee48549b8ebf2f3ddf6efd74dd8d4c4313904645cc2"


def sources():
    names = {"national_illness": "ili", "exchange_rate": "exchange"}
    with (ROOT / "configs/sources.csv").open() as file:
        return {names[Path(row["file"]).stem]: row for row in csv.DictReader(file)}


def verify(content, expected):
    digest = hashlib.sha256(content).hexdigest()
    if digest != expected:
        raise ValueError(f"Unexpected data checksum {digest}. Expected {expected}.")


def download(url):
    context = ssl.create_default_context(cafile=certifi.where())
    with urlopen(url, timeout=90, context=context) as response:
        return response.read()


def fetch_etth1():
    """Keep the original 600 days and the next 125 full days in distinct files."""
    folder = ROOT / "baselines/etth1/data"
    parts = (
        ("ETTh1-OT.csv", 0, 14400, OT_SHA),
        ("ETTh1-future.csv", 14400, 17400, FUTURE_SHA),
    )
    missing = []
    for name, start, end, checksum in parts:
        path = folder / name
        if path.is_file():
            verify(path.read_bytes(), checksum)
        else:
            missing.append((path, start, end, checksum))
    if missing:
        content = download(ETT_URL)
        verify(content, ETT_SHA)
        header, *rows = csv.reader(content.decode().splitlines())
        folder.mkdir(parents=True, exist_ok=True)
        for path, start, end, checksum in missing:
            # Preserve the exact decimal strings from the original CSV.
            data = "".join(f"{r[0]},{r[-1]}\n" for r in [header, *rows[start:end]]).encode()
            verify(data, checksum)
            path.write_bytes(data)
    return folder / "ETTh1-OT.csv"


def fetch(dataset):
    """Refuse to overwrite a modified dataset, even when the name matches."""
    if dataset == "etth1":
        return fetch_etth1()
    row = sources()[dataset]
    path = ROOT / row["file"]
    if path.exists():
        verify(path.read_bytes(), row["sha256"])
    else:
        content = download(row["url"])
        verify(content, row["sha256"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return path


@lru_cache(maxsize=2)
def series(dataset):
    """Fit the scaler only on the first 70%. OT is always the last channel."""
    row = sources()[dataset]
    path = ROOT / row["file"]
    if not path.exists():
        raise FileNotFoundError(f"Run python -m loops.data {dataset} first.")
    verify(path.read_bytes(), row["sha256"])
    frame = pd.read_csv(path)
    channels = [c for c in frame if c not in ("date", "OT")] + ["OT"]
    x = frame[channels].to_numpy(dtype=float)
    train_end = int(0.7 * len(x))
    test_start = len(x) - int(0.2 * len(x))
    train = x[:train_end]
    z = (x - train.mean(0)) / train.std(0)
    return z, train_end, test_start, channels


@lru_cache(maxsize=5)
def targets(dataset, horizon):
    values, _, start, _ = series(dataset)
    origins = np.arange(start, len(values) - horizon + 1)
    # The original data loader excludes the last incomplete batch.
    origins = origins[: len(origins) // BATCH_SIZE * BATCH_SIZE]
    return values[origins[:, None] + np.arange(horizon)].astype(np.float32)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("datasets", nargs="+", choices=["ili", "exchange", "etth1"])
    for name in cli.parse_args().datasets:
        print(fetch(name).relative_to(ROOT), "SHA-256 OK")
