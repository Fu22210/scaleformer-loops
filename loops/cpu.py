"""Audit the measured early-exit runs independently of the training-time forecasts."""

import numpy as np
import pandas as pd


def read_prefixes(folder):
    for path in sorted(folder.glob("prefix-*.npz")):
        _, horizon, repeat = path.stem.split("-")
        with np.load(path, allow_pickle=False) as data:
            val = data["val"].mean(axis=0)
            test = data["test"]
            actual = data["actual"]
            depth = int(val.argmin()) + 1
            if int(data["k"]) != depth or int(data["calls"]) != depth * len(test):
                raise ValueError(f"Depth or measured call count mismatch in {path.name}")
            np.testing.assert_allclose(actual, test[:, depth - 1], atol=2e-6)
            yield dict(
                horizon=int(horizon),
                repeat=int(repeat),
                windows=len(test),
                selected=depth,
                prefix_mse=actual.mean(dtype=float),
                full_mse=test[:, -1].mean(dtype=float),
                **{f"val{i + 1}": v for i, v in enumerate(val)},
                **{f"test{i + 1}": v for i, v in enumerate(test.mean(axis=0, dtype=float))},
            )


def read_gates(folder):
    for path in sorted(folder.glob("gate-*.npz")):
        _, horizon, repeat = path.stem.split("-")
        with np.load(path, allow_pickle=False) as data:
            cutoff = float(data["threshold"])
            np.testing.assert_allclose(cutoff, np.median(data["val_score"]), rtol=1e-6)
            mask = data["refine"]
            np.testing.assert_array_equal(mask, data["score"] > cutoff)
            np.testing.assert_equal(int(data["calls"]), int(3 * len(mask) + mask.sum()))
            prev, final = data["mse3"], data["mse4"]
            np.testing.assert_allclose(
                data["routed"], np.where(mask, final, prev), atol=1e-5, rtol=1e-4
            )
            yield dict(
                horizon=int(horizon),
                repeat=int(repeat),
                windows=len(mask),
                cutoff=cutoff,
                step3=prev.mean(),
                step4=final.mean(),
                skip_rate=1 - mask.mean(),
                gated_mse=data["routed"].mean(),
                calls=int(data["calls"]),
                random_expected=(1 - mask.mean()) * prev.mean() + mask.mean() * final.mean(),
            )


def latency(folder, prefixes):
    """Report batch latency. The selected policy reuses measured times for its chosen depth."""
    times = pd.read_csv(folder / "cpu_times.csv", dtype={"policy": str})
    wide = times.pivot(index=["repeat", "cycle", "batch"], columns="policy", values="ms")
    if times["size"].ne(32).any() or wide.isna().any().any() or (wide <= 0).any().any():
        raise ValueError("Missing or invalid timing measurement")
    gate = pd.read_csv(folder / "cpu_gate.csv")
    np.testing.assert_array_equal(gate.steps == 4, gate.score > gate.threshold)
    for rep, run in gate.groupby("repeat"):
        with np.load(folder / f"prefix-24-{rep}.npz") as raw:
            selected = raw["test"][run.window.to_numpy() - 1, run.steps.to_numpy() - 1]
            np.testing.assert_allclose(run.mse, selected, rtol=4e-5, atol=3e-5)
    depths = prefixes.query("horizon==24").set_index("repeat").selected
    wide["selected"] = [row[str(depths.at[key[0]])] for key, row in wide.iterrows()]
    for name in wide:
        t = wide[name]
        yield dict(
            policy=name,
            n=len(t),
            p25=t.quantile(0.25),
            median_ms=t.median(),
            p75=t.quantile(0.75),
            speed_ratio=wide["4"].median() / t.median(),
            paired_ratio=(wide["4"] / t).median(),
        )


def audit(folder):
    prefixes = pd.DataFrame(read_prefixes(folder))
    gates = pd.DataFrame(read_gates(folder))
    if not prefixes.empty:
        summary = (
            prefixes.groupby("horizon")
            .agg(
                n=("repeat", "size"),
                mean_depth=("selected", "mean"),
                full_mse=("full_mse", "mean"),
                prefix_mse=("prefix_mse", "mean"),
                prefix_sd=("prefix_mse", "std"),
            )
            .reset_index()
        )
        summary["saved_calls"] = 1 - summary.mean_depth / 4
        summary["mse_reduction"] = 1 - summary.prefix_mse / summary.full_mse
        yield "prefix_runs", prefixes
        yield "prefix", summary
        if (folder / "cpu_times.csv").exists():
            yield "timings", pd.DataFrame(latency(folder, prefixes))
    if not gates.empty:
        yield "gate_runs", gates
        columns = ["step3", "step4", "skip_rate", "gated_mse", "random_expected"]
        yield "gate", gates.groupby("horizon")[columns].mean().reset_index()
