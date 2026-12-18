"""Время прогноза для 25 окон на одном потоке CPU. Загрузка весов вне замера."""

import argparse
import random
from pathlib import Path
from time import perf_counter_ns

import pandas as pd
import torch
from model import ROOT, SEEDS, ForecastModel, read_data
from transfer import future_windows


def load_model(folder, name, seed, scale):
    net = ForecastModel(name, scale)
    weights = folder / f"{name}_{seed}" / "best.pt"
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return net.eval()


@torch.inference_mode()
def measure(folder, rounds=10):
    torch.set_num_threads(1)
    rng = random.Random(2022)
    _, _, test, dates, scale = read_data()
    x, _, hours = future_windows(test, dates)
    records = []
    for seed in SEEDS:
        shared = load_model(folder, "shared", seed, scale)
        direct = load_model(folder, "direct", seed, scale)
        methods = {
            "full": lambda x, h: shared(x, h)[-1],
            "last_only": shared.last_only,
            "direct": lambda x, h: direct(x, h)[-1],
        }
        for batch, (inputs, hour) in enumerate(zip(x.split(25), hours.split(25))):
            torch.testing.assert_close(
                shared.last_only(inputs, hour), shared(inputs, hour, cut=True)[-1], atol=0, rtol=0
            )
            for predict in methods.values():
                predict(inputs, hour)
            order = list(methods)
            for cycle in range(rounds):
                rng.shuffle(order)
                for name in order:
                    predict = methods[name]
                    start = perf_counter_ns()
                    prediction = predict(inputs, hour)
                    elapsed = (perf_counter_ns() - start) / 1e6
                    assert prediction.shape == (25, 24)
                    records.append((seed, batch, cycle, name, elapsed))
    return pd.DataFrame(records, columns=["seed", "batch", "round", "method", "ms"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights", type=Path, default=ROOT / "extended")
    cli.add_argument("--out", type=Path, default=ROOT / "analysis-output/future-times.csv")
    args = cli.parse_args()
    times = measure(args.weights)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    times.to_csv(args.out, index=False)
    print(times.groupby("method").ms.quantile([0.25, 0.50, 0.75]).unstack())
