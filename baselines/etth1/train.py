"""Обучение на CPU. Пример: python train.py --jobs 3 --out rerun"""

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from model import CONTROLS, DATA_SHA, MAIN, SEEDS, ForecastModel, objective, read_data
from schemes import PARTIAL

STEPS, BATCH, INTERVAL = 600, 24, 60
LR, DECAY = 0.002, 0.01


def batches(seed, size, steps=STEPS):
    g = torch.Generator().manual_seed(seed + 50000)
    return torch.randint(size, (steps, BATCH), generator=g)


@torch.inference_mode()
def predict(net, data, cut=False):
    x, _, h = data
    net.eval()
    return net(x, h, cut=cut)


def fit_one(name, seed, folder, steps=STEPS):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    tr, va, te, dates, scale = read_data()
    model = ForecastModel(name, scale)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY)
    x, y, h = tr
    indices = batches(seed, len(y), steps)
    signature = hashlib.sha256(indices.numpy().tobytes()).hexdigest()
    best = float("inf")
    losses, checks = [], []
    start = time.perf_counter()
    for step, ix in enumerate(indices, start=1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        predictions = model(x[ix], h[ix])
        loss = objective(predictions, y[ix], model.factors, scale)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
        if step % INTERVAL == 0:
            val = float((predict(model, va)[-1] - va[1]).abs().mean())
            checks.append([step, float(np.mean(losses[-INTERVAL:])), val])
            if val < best:
                best = val
                checkpoint = deepcopy(model.state_dict())
                best_step = step
    elapsed = time.perf_counter() - start
    model.load_state_dict(checkpoint)
    assert abs(float((predict(model, va)[-1] - va[1]).abs().mean()) - best) < 1e-6
    outputs = predict(model, te)
    assert all(p.isfinite().all() for p in outputs)
    test_pred = outputs[-1]
    result = dict(
        name=name,
        seed=seed,
        n_params=sum(p.numel() for p in model.parameters()),
        steps=steps,
        batch=BATCH,
        lr=LR,
        weight_decay=DECAY,
        data_sha=DATA_SHA,
        batches_sha=signature,
        factors=list(model.factors),
        scale=scale,
        best_step=best_step,
        best_val=best,
        seconds=elapsed,
        mae=float((test_pred - te[1]).abs().mean()),
        mse=float((test_pred - te[1]).square().mean()),
        torch=str(torch.__version__),
    )
    run = Path(folder) / f"{name}_{seed}"
    run.mkdir(parents=True, exist_ok=True)
    arrays = {f"step_{k + 1}": p.numpy() for k, p in enumerate(outputs)}
    if name == "shared":
        arrays["cut"] = predict(model, te, cut=True)[-1].numpy()
    np.savez_compressed(
        run / "predictions.npz",
        **arrays,
        y=te[1].numpy(),
        dates=dates.strftime("%Y-%m-%d").to_numpy(dtype="U10"),
        checks=np.asarray(checks),
        train_loss=np.asarray(losses),
    )
    torch.save(checkpoint, run / "best.pt")
    (run / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return f"{name:<14} seed={seed:2}  {best_step:3} steps  val={best:.4f}  {elapsed:.1f} s"


def launch():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--out", default="rerun", type=Path)
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--models", nargs="+", choices=MAIN + CONTROLS + PARTIAL)
    choices.add_argument(
        "--partitions", action="store_true", help="13 схем с двумя и тремя блоками"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--steps", type=int, default=STEPS)
    args = parser.parse_args()
    if args.steps < INTERVAL or args.steps % INTERVAL:
        raise SystemExit(f"Число шагов должно быть положительным и кратным {INTERVAL}.")
    folder = args.out.resolve()
    folder.mkdir(exist_ok=True, parents=True)
    models = PARTIAL if args.partitions else args.models or MAIN + CONTROLS
    plan = [(m, s, folder) for s in args.seeds for m in models]
    for m, s, _ in plan:
        if (folder / f"{m}_{s}").exists():
            raise SystemExit(f"Уже есть {m}_{s}. Укажите новый --out для независимого запуска.")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        tasks = [pool.submit(fit_one, *spec, args.steps) for spec in plan]
        for i, t in enumerate(tasks):
            print(f"[{i + 1}/{len(tasks)}]", t.result(), flush=True)


if __name__ == "__main__":
    launch()
