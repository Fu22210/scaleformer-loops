"""Оценка готовых весов ETTh1 на следующих 125 сутках без дообучения."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from model import CONTEXT, HORIZON, ROOT, SEEDS, ForecastModel, read_data, resize
from schemes import PARTIAL, choose
from train import predict

FUTURE_SHA = "2e81e3eabf8f749a7ffe2ed91a824e22743a29f0c9232827f3c8e29e015f8e83"


def future_windows(test, dates):
    """В полночь доступны ровно 96 предыдущих часов, в том числе из старого теста."""
    path = ROOT / "data/ETTh1-future.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != FUTURE_SHA:
        raise ValueError("Check ETTh1-future.csv with python -m loops.data etth1")
    frame = pd.read_csv(path, parse_dates=["date"])
    expected = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=125 * HORIZON, freq="h")
    assert pd.DatetimeIndex(frame.date).equals(expected)
    prior = test[1].flatten()[-CONTEXT:]
    values = torch.cat([prior, torch.tensor(frame.OT.to_numpy(), dtype=prior.dtype)])
    windows = values.unfold(0, CONTEXT + HORIZON, HORIZON)
    x, y = windows[:, :CONTEXT], windows[:, CONTEXT:]
    assert torch.equal(x[0], prior) and torch.equal(x[1:, -HORIZON:], y[:-1])
    return x, y, torch.zeros(len(x), dtype=torch.long)


def last_pass(net, x, inputs, prediction):
    """Для двух контрольных прогнозов меняем по одному входу последнего блока."""
    history, draft, positions = inputs
    empty = torch.zeros_like(draft)

    def center(guess):
        return torch.cat([history, guess], 1).mean(1, keepdim=True)

    def run(guess, mean):
        output = net.blocks[0](history, guess, positions, center=mean)
        return x[:, -1:] + net.scale * output

    torch.testing.assert_close(run(draft, center(draft)), prediction)
    return {
        "zero_draft": run(empty, center(draft)),
        "new_center": run(draft, center(empty)),
        "cut": run(empty, center(empty)),
    }


@torch.inference_mode()
def evaluate(net, validation, future):
    # На валидации выбираем одну глубину для всех следующих суток.
    outputs = predict(net, validation)
    errors = [float((resize(p, HORIZON) - validation[1]).abs().mean()) for p in outputs]
    depth = int(np.argmin(errors)) + 1
    x, _, hour = future
    calls = []
    hooks = [
        block.register_forward_pre_hook(lambda module, args: calls.append(args))
        for block in net.blocks
    ]
    try:
        prefix = net(x, hour, stop_at=depth)
        assert len(calls) == depth
        calls.clear()
        full = predict(net, future)
        assert len(calls) == len(net.factors)
    finally:
        for hook in hooks:
            hook.remove()
    torch.testing.assert_close(prefix[-1], full[depth - 1])
    controls = last_pass(net, x, calls[-1], full[-1])
    # Сброс на последнем шаге полностью разрывает связь с предыдущими прогнозами.
    torch.testing.assert_close(controls["cut"], predict(net, future, cut=True)[-1])
    torch.testing.assert_close(net.last_only(x, hour), controls["cut"], rtol=0, atol=0)
    modes = {"full": full[-1], "early": resize(prefix[-1], HORIZON), **controls}
    return dict(validation=np.asarray(errors), **{k: v.numpy() for k, v in modes.items()})


def new_runs(folder):
    rows = []
    for name in PARTIAL:
        for seed in SEEDS:
            run = folder / f"{name}_{seed}"
            row = json.loads((run / "metrics.json").read_text())
            assert (row["name"], row["seed"], row["steps"]) == (name, seed, 600)
            rows.append(row)
    result = pd.DataFrame(rows)
    result["rmse"] = np.sqrt(result.mse)
    return result


def run(args):
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    extra = new_runs(args.partial)
    short = pd.concat([pd.read_csv(args.tables / "runs.csv"), extra], ignore_index=True)
    long = pd.read_csv(args.tables / "long-runs.csv")
    assert short.groupby("seed").batches_sha.nunique().eq(1).all()
    assert short.groupby("name").seed.nunique().eq(len(SEEDS)).all()
    for filename in ("runs.csv", "long-runs.csv"):
        origin, target = args.tables / filename, args.out / filename
        if origin.resolve() != target.resolve():
            target.write_bytes(origin.read_bytes())
    extra.to_csv(args.out / "partial-runs.csv", index=False)
    chosen = choose(short)
    chosen.to_csv(args.out / "selection.csv", index=False)
    print("Выбор по валидации", chosen.to_string(index=False), sep="\n", flush=True)

    _, validation, test, dates, scale = read_data()
    future = future_windows(test, dates)
    for frame, root in ((short, args.short), (long, args.long)):
        for row in frame.itertuples():
            net = ForecastModel(row.name, scale)
            folder = args.partial if row.name in PARTIAL else root
            key = f"{row.name}_{row.seed}"
            state = torch.load(folder / key / "best.pt", map_location="cpu", weights_only=True)
            net.load_state_dict(state)
            result = evaluate(net, validation, future)
            np.testing.assert_allclose(result["validation"][-1], row.best_val, atol=2e-6)
            dest = args.out / "future" / str(row.steps)
            dest.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dest / f"{key}.npz", **result)
        print(f"Оценено моделей за {frame.steps.iloc[0]} шагов — {len(frame)}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--short", type=Path, default=ROOT / "results")
    cli.add_argument("--long", type=Path, default=ROOT / "extended")
    cli.add_argument("--partial", type=Path, default=ROOT / "partial")
    cli.add_argument("--tables", type=Path, default=ROOT / "tables")
    cli.add_argument("--out", type=Path, default=ROOT / "analysis-output")
    run(cli.parse_args())
