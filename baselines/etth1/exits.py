"""Дополнительная проверка фиксированного выхода по валидации для каждой обученной сети C."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from model import SEEDS, ForecastModel, read_data, resize


@torch.inference_mode()
def evaluate_exits(folder, seeds=SEEDS):
    torch.set_num_threads(1)
    _, va, te, _, scale = read_data()
    rows = []
    for seed in seeds:
        run = Path(folder) / f"shared_{seed}"
        net = ForecastModel("shared", scale)
        net.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
        net.eval()
        guesses = net(va[0], va[2])
        val = [float((resize(p, 24) - va[1]).abs().mean()) for p in guesses]
        depth = int(np.argmin(val)) + 1
        # Один выбор для всего теста. Проверяем число фактически выполненных вызовов.
        calls = []
        hook = net.blocks[0].register_forward_hook(lambda b, args, y: calls.append(y.shape[1]))
        pred = net(te[0], te[2], stop_at=depth)[-1]
        hook.remove()
        assert len(calls) == depth
        with np.load(run / "predictions.npz", allow_pickle=False) as data:
            np.testing.assert_allclose(pred, data[f"step_{depth}"], atol=1e-5, rtol=2e-6)
            test = [
                float((resize(torch.from_numpy(data[f"step_{i}"]), 24) - te[1]).abs().mean())
                for i in range(1, 5)
            ]
        selected = float((resize(pred, 24) - te[1]).abs().mean())
        assert abs(selected - test[depth - 1]) < 1e-5
        row = dict(seed=seed, chosen=depth, selected_mae=selected, final_mae=test[3])
        row.update({f"val_{i + 1}": v for i, v in enumerate(val)})
        row.update({f"test_{i + 1}": v for i, v in enumerate(test)})
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results", type=Path)
    parser.add_argument("--dest", default="analysis-output", type=Path)
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    stats = evaluate_exits(args.out)
    stats.to_csv(args.dest / "exits.csv", index=False)
    print(stats.round(4).to_string(index=False))
    print(stats.mean().round(5).to_string())
