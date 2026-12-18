"""Audit the published reference values against Scaleformer v4 using pdftotext -layout."""

import argparse
import re
import subprocess
from pathlib import Path

import pandas as pd

from .data import ROOT

DATASETS = ("exchange", "weather", "electricity", "traffic", "ili")
FAMILIES = ("FEDformer", "Autoformer", "Informer", "Reformer", "Performer")
COLUMNS = ["table", "dataset", "horizon", "model", "loss", "mse", "mae"]


def rows(text, table, columns, count):
    """Read only lines containing one horizon and a complete set of metric pairs."""
    start = text.index(f"Table {table}: Comparison")
    section = text[start:].splitlines()[:70]
    result = []
    for line in section:
        if not re.match(r"^\s*(24|32|48|64|96|192|336|720)\s+", line):
            continue
        fields = [word.split("±")[0] for word in line.split()]
        values = [float(v) for v in fields if re.fullmatch(r"\d+(?:\.\d+)?", v)]
        if len(values) == 1 + columns:
            result.append((int(values[0]), values[1:]))
        if len(result) == count:
            return result
    raise ValueError(f"Table {table}: expected {count} rows, found {len(result)}. Use v4.")


def records(text):
    # Table 1 lists five backbone pairs for each of five datasets and four horizons.
    for i, (h, fields) in enumerate(rows(text, 1, 20, 20)):
        for j, name in enumerate(FAMILIES):
            base = 4 * j
            yield [1, DATASETS[i // 4], h, name, "mse", *fields[base : base + 2]]
            yield [1, DATASETS[i // 4], h, name + "MS", "adaptive", *fields[base + 2 : base + 4]]

    # Table 7 varies the architecture and objective independently.
    for i, (h, fields) in enumerate(rows(text, 7, 8, 32)):
        family = ("Informer", "Autoformer")[i // 16]
        for j in range(4):
            model = family if j < 2 else family + "MS"
            loss = ("mse", "adaptive")[j % 2]
            yield [7, DATASETS[(i // 4) % 4], h, model, loss, *fields[2 * j : 2 * j + 2]]

    # Only the interpolated, penultimate outputs are additional reference values.
    for i, (h, fields) in enumerate(rows(text, 5, 8, 16)):
        for j, model in enumerate(("AutoformerMS", "InformerMS")):
            start = 4 * j + 2
            yield [5, DATASETS[i // 4], h, model, "interpolate", *fields[start : start + 2]]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pdf", type=Path)
    args = cli.parse_args()
    text = subprocess.check_output(
        ["pdftotext", "-layout", str(args.pdf.resolve()), "-"], encoding="utf-8"
    )
    measured = pd.DataFrame(records(text), columns=COLUMNS)
    expected = pd.read_csv(ROOT / "evidence/paper.csv")
    pd.testing.assert_frame_equal(measured, expected, check_exact=True)
    print(f"Verified {len(expected)} published MSE/MAE pairs in Tables 1, 5 and 7.")
