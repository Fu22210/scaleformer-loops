"""Проверка сохранённых ошибок, парные сравнения и временной блочный bootstrap."""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MAIN = ("direct", "untied", "shared")
EXTRA = ("no_feedback", "untied_small", "flat_loop")
PAIRS = [("untied", "direct"), ("shared", "direct"), ("shared", "untied")]
DIAGNOSTIC = [
    ("shared", "no_feedback"),
    ("no_feedback", "direct"),
    ("shared", "untied_small"),
    ("shared", "flat_loop"),
    ("shared", "cut"),
    ("direct", "last"),
    ("shared", "last"),
]
NAMES = dict(
    direct="Transformer",
    untied="Scaleformer · разные веса",
    shared="Scaleformer · общие веса",
    no_feedback="Без передачи прогноза",
    untied_small="Узкие независимые блоки",
    flat_loop="Четыре прохода по 24 ч",
    cut="Отключение после обучения",
    last="Последнее значение",
    yesterday="Повтор прошлых суток",
)


def collect(folder, main_only=False):
    folder = Path(folder)
    seeds = sorted(int(p.name.rsplit("_", 1)[1]) for p in folder.glob("direct_*"))
    assert seeds
    frame = pd.read_csv(ROOT / "data/ETTh1-OT.csv", parse_dates=["date"])
    dates = frame.date.iloc[-2880::24].dt.strftime("%Y-%m-%d").to_numpy()
    values = frame.OT.to_numpy(dtype=np.float32).astype(float)
    obs = values[-2880:].reshape(-1, 24)
    history = np.stack([values[t - 96 : t] for t in range(len(values) - 2880, len(values), 24)])
    rows, preds, levels, curves, cuts = [], {}, {}, {}, []
    for name in MAIN if main_only else MAIN + EXTRA:
        paths, checks = [], []
        for seed in seeds:
            run = folder / f"{name}_{seed}"
            meta = json.loads((run / "metrics.json").read_text())
            assert (meta["name"], meta["seed"]) == (name, seed)
            with np.load(run / "predictions.npz", allow_pickle=False) as data:
                assert np.array_equal(data["dates"], dates) and np.array_equal(data["y"], obs)
                runs = [data[f"step_{i + 1}"].astype(float) for i in range(len(meta["factors"]))]
                paths.append(runs)
                checks.append(data["checks"])
                if name == "shared":
                    cuts.append(data["cut"].astype(float))
            diff = runs[-1] - obs
            assert np.isclose(abs(diff).mean(), meta["mae"]) and np.isclose(
                (diff**2).mean(), meta["mse"]
            )
            rows.append({**meta, "rmse": np.sqrt(meta["mse"])})
        levels[name] = [np.stack(lev) for lev in zip(*paths)]
        preds[name] = levels[name][-1]
        curves[name] = np.stack(checks)
    preds["cut"] = np.stack(cuts)
    preds["last"] = np.broadcast_to(history[None, :, -1:], preds["direct"].shape)
    preds["yesterday"] = np.broadcast_to(history[None, :, -24:], preds["direct"].shape)
    log = pd.DataFrame(rows)
    assert log.groupby("seed").batches_sha.nunique().eq(1).all()
    assert log[["steps", "batch", "lr", "weight_decay", "data_sha"]].nunique().eq(1).all()
    errors = {name: p - obs for name, p in preds.items()}
    daily = {name: abs(d).mean(axis=-1) for name, d in errors.items()}
    return dict(
        dates=dates,
        seeds=seeds,
        log=log,
        obs=obs,
        history=history,
        preds=preds,
        levels=levels,
        curves=curves,
        errors=errors,
        daily=daily,
    )


def summary(bundle):
    result = []
    for name, diff in bundle["errors"].items():
        mae = abs(diff).mean(axis=(1, 2))
        mse = (diff**2).mean(axis=(1, 2))
        runs = bundle["log"].query("name == @name")
        trained = bundle["log"].query("name == 'shared'") if name == "cut" else runs
        result.append(
            dict(
                name=name,
                params=int(trained.n_params.iloc[0]) if len(trained) else 0,
                n=len(trained),
                mae=mae.mean(),
                sd=mae.std(ddof=1) if len(trained) > 1 else np.nan,
                median=np.median(mae),
                mse=mse.mean(),
                rmse=np.sqrt(mse).mean(),
                val=runs.best_val.mean(),
                mean_step=runs.best_step.mean(),
            )
        )
    return pd.DataFrame(result).set_index("name")


def paired_bootstrap(gaps, block=7, repeats=10_000):
    """Форма gaps — [сравнение, seed, сутки]. Общие индексы seed и дат для всех моделей."""
    rng = np.random.default_rng(20261218 + block)
    count, n, days = gaps.shape
    # Циклические блоки с одинаковым шансом попадания каждого тестового дня.
    starts = rng.integers(days, size=(repeats, (days + block - 1) // block))
    idx = ((starts[:, :, None] + np.arange(block)) % days).reshape(repeats, -1)[:, :days]
    seed_idx = rng.integers(n, size=(repeats, n))
    seed_w = (seed_idx[:, :, None] == np.arange(n)).mean(axis=1)
    # Сначала усредняем по выбранным запускам, затем по одним и тем же тестовым датам.
    estimates = np.empty((count, repeats))
    for j, gap in enumerate(gaps):
        mean_by_day = seed_w @ gap
        estimates[j] = np.take_along_axis(mean_by_day, idx, 1).mean(1)
    return np.percentile(estimates, [2.5, 97.5], axis=1).T


def sign_flip(delta):
    """Двусторонний точный тест для парных разностей по seed при фиксированных датах."""
    signs = np.asarray(list(product((-1, 1), repeat=len(delta))))
    observed = abs(delta.mean())
    return float((abs((signs * delta).mean(1)) >= observed - 1e-12).mean())


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def compare(daily, pairs=PAIRS, test=True):
    gaps = np.stack([daily[a] - daily[b] for a, b in pairs])
    d = gaps.mean(2)
    result = pd.DataFrame(
        dict(
            left=[a for a, _ in pairs],
            right=[b for _, b in pairs],
            delta=d.mean(1),
            sd=d.std(axis=1, ddof=1),
            percent=[100 * v.mean() / daily[b].mean() for v, (_, b) in zip(d, pairs)],
            seeds_better=(d < 0).sum(1),
            days_better=(gaps.mean(1) < 0).sum(1),
        )
    )
    for size in [7, 3, 14] if test else [7]:
        result[[f"low{size}", f"high{size}"]] = paired_bootstrap(gaps, block=size)
    if test:
        result["p"] = [sign_flip(row) for row in d]
        result["p_holm"] = holm(result.p)
    return result


def per_level(bundle):
    """Оцениваем каждый черновик на одном и том же почасовом таргете после интерполяции."""
    target = bundle["obs"]
    result = []
    for name in ("untied", "shared", "no_feedback", "untied_small", "flat_loop"):
        for i, pred in enumerate(bundle["levels"][name]):
            length = pred.shape[-1]
            centers = (np.arange(length) + 0.5) * 24 / length - 0.5
            hourly = np.stack(
                [np.interp(np.arange(24), centers, row) for row in pred.reshape(-1, length)]
            ).reshape(*pred.shape[:2], 24)
            by_seed = abs(hourly - target).mean((1, 2))
            result.append(
                dict(
                    name=name, step=i + 1, values=length, mae=by_seed.mean(), sd=by_seed.std(ddof=1)
                )
            )
    return pd.DataFrame(result)


def save_tables(bundle, folder, prefix=""):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    by_hour = pd.DataFrame(
        {k: abs(d).mean((0, 1)) for k, d in bundle["errors"].items()},
        index=pd.Index(range(1, 25), name="lead"),
    )
    by_day = pd.DataFrame(
        {k: v.mean(0) for k, v in bundle["daily"].items()},
        index=pd.Index(bundle["dates"], name="date"),
    )
    tables = {
        "summary": summary(bundle).reset_index(),
        "primary": compare(bundle["daily"]),
        "controls": compare(bundle["daily"], DIAGNOSTIC, False),
        "runs": bundle["log"],
        "intermediate": per_level(bundle),
        "by_hour": by_hour.reset_index(),
        "by_day": by_day.reset_index(),
    }
    for key, df in tables.items():
        df.to_csv(folder / f"{prefix}{key}.csv", index=False)
    return tables


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results", type=Path)
    parser.add_argument("--dest", default="analysis-output", type=Path)
    args = parser.parse_args()
    tables = save_tables(collect(args.out), args.dest)
    for name in ("summary", "primary", "controls", "intermediate"):
        print(tables[name].round(5).to_string(index=False))
