"""Длительное обучение и выбор общей глубины выхода по валидации."""

from pathlib import Path

import numpy as np
from analysis import EXTRA, MAIN, PAIRS, collect, compare, save_tables, summary
from exits import evaluate_exits


def selected_error(bundle, exits):
    result = []
    for i, row in enumerate(exits.itertuples()):
        assert row.seed == bundle["seeds"][i]
        p = bundle["levels"]["shared"][row.chosen - 1][i]
        loc = (np.arange(p.shape[1]) + 0.5) * 24 / p.shape[1] - 0.5
        pred = np.stack([np.interp(np.arange(24), loc, v) for v in p])
        result.append(abs(pred - bundle["obs"]).mean(axis=1))
    result = np.stack(result)
    np.testing.assert_allclose(result.mean(1), exits.selected_mae, atol=1e-6)
    return result


def compare_exits(bundle, exits):
    daily = {**bundle["daily"], "selected": selected_error(bundle, exits)}
    return compare(
        daily, [("selected", "shared"), ("selected", "last"), ("selected", "direct")], False
    )


def audit_short_long(primary, extra, short_folder, long_folder):
    assert primary["seeds"] == extra["seeds"]
    assert np.array_equal(primary["dates"], extra["dates"])
    assert np.array_equal(primary["obs"], extra["obs"])
    for name in MAIN + EXTRA:
        checks = primary["curves"][name]
        np.testing.assert_array_equal(checks, extra["curves"][name][:, : checks.shape[1]])
        for seed in primary["seeds"]:
            p = f"{name}_{seed}/predictions.npz"
            with np.load(short_folder / p) as a, np.load(long_folder / p) as b:
                np.testing.assert_array_equal(
                    a["train_loss"], b["train_loss"][: len(a["train_loss"])]
                )


def run(short_folder=Path("results"), long_folder=Path("extended"), output=Path("analysis-output")):
    output.mkdir(exist_ok=True, parents=True)
    primary = collect(short_folder)
    extra = collect(long_folder)
    audit_short_long(primary, extra, short_folder, long_folder)
    for bundle, folder, prefix in [(primary, short_folder, ""), (extra, long_folder, "long-")]:
        save_tables(bundle, output, prefix)
        exits = evaluate_exits(folder, bundle["seeds"])
        exits.to_csv(output / f"{prefix}exits.csv", index=False)
        compare_exits(bundle, exits).to_csv(output / f"{prefix}exits-comparison.csv", index=False)
    overall = summary(extra)
    overall_pairs = compare(extra["daily"], PAIRS, False)
    overall_pairs.to_csv(output / "long-pairs.csv", index=False)
    print(overall.round(5).to_string())
    print(overall_pairs.round(5).to_string(index=False))
    depth = exits["chosen"].mean()
    print(f"Длинная серия, глубина {depth:.3f}, MAE {exits.selected_mae.mean():.5f}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short", type=Path, default="results")
    parser.add_argument("--long", type=Path, default="extended")
    parser.add_argument("--dest", type=Path, default="analysis-output")
    a = parser.parse_args()
    run(a.short, a.long, a.dest)
