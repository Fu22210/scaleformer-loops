import numpy as np
import pandas as pd
import pytest

from loops.collect import KEY
from loops.data import ROOT
from loops.report import build
from loops.train import grid

EVIDENCE = ROOT / "evidence"


def test_experiment_ids_are_unique():
    jobs = list(grid()) + list(grid(paired=True))
    assert len({job.tag for job in jobs}) == len(jobs)
    assert len(list(grid())) == 64
    assert len(list(grid(paired=True))) == 80


def test_all_planned_runs_are_present_exactly_once():
    expected = set()
    for study in ("main", "paired"):
        for job in grid(paired=study == "paired"):
            for repeat in range(job.repeats):
                row = {**vars(job), "study": study, "repeat": repeat}
                expected.add(tuple(row[key] for key in KEY))
    runs = pd.read_csv(EVIDENCE / "runs.csv")
    assert len(runs) == len(expected)
    assert set(runs[KEY].itertuples(index=False, name=None)) == expected
    matched = runs.query("study == 'paired'").groupby(["horizon", "seed"])
    assert matched.ngroups == 20
    assert matched.device.nunique().eq(1).all()
    assert matched.variant.nunique().eq(4).all()


def test_results_rebuild_offline():
    tables = dict(build(EVIDENCE))
    assert set(tables) == {p.stem for p in (ROOT / "results").glob("*.csv")}
    for name, table in tables.items():
        saved = pd.read_csv(ROOT / f"results/{name}.csv")
        pd.testing.assert_frame_equal(
            table.reset_index(drop=True), saved, check_dtype=False, rtol=1e-6, atol=1e-8, obj=name
        )


def test_epoch_history_matches_training_records():
    runs = pd.read_csv(EVIDENCE / "runs.csv").set_index(KEY).sort_index()
    traces = pd.read_csv(EVIDENCE / "epochs.csv")
    grouped = traces.groupby(KEY)
    np.testing.assert_array_equal(grouped.size(), runs.epochs)
    best = traces.loc[grouped.val_loss.idxmin()].set_index(KEY).sort_index()
    np.testing.assert_array_equal(best.epoch, runs.best_epoch)
    # Informer and Reformer sample attention positions again on the final evaluation.
    deterministic = ~runs.index.get_level_values("model").str.startswith(("Informer", "Reformer"))
    np.testing.assert_allclose(
        best.test_loss[deterministic], runs.mse[deterministic], rtol=1e-5, atol=1e-6
    )
    passes = pd.read_csv(EVIDENCE / "passes.csv").query("scale==1").set_index(KEY).sort_index()
    np.testing.assert_allclose(passes.mse, runs.mse, rtol=3e-6)
    np.testing.assert_allclose(passes.mae, runs.mae, rtol=3e-6)


def test_example_windows_and_report_agree():
    frame = pd.read_csv(EVIDENCE / "windows24.csv")
    assert len(frame) == 800 and (frame.delta < 0).sum() == 203
    assert frame.case.dropna().tolist() == ["hurts", "helps"]
    np.testing.assert_allclose(frame.delta, frame.mse4 - frame.mse3, atol=1e-6)
    steps = pd.read_csv(EVIDENCE / "scales.csv")
    for scale, g in steps.groupby("scale"):
        assert len(g[g.part == "forecast"]) * scale == 24
        assert len(g[g.part == "history"]) * scale == 32


def test_paper_values_never_replace_measured_results():
    comparison = pd.read_csv(ROOT / "results/paper_comparison.csv")
    row = comparison.query(
        "dataset=='ili' and horizon==24 and model=='InformerMS' and table==1"
    ).iloc[0]
    assert row.mse_paper == 3.742
    assert row.mse_measured == pytest.approx(3.718916, abs=1e-6)


def test_etth1_report_uses_actual_runs():
    folder = ROOT / "baselines/etth1/tables"
    for prefix in ("", "long-"):
        raw = pd.read_csv(folder / f"{prefix}runs.csv")
        summary = pd.read_csv(folder / f"{prefix}summary.csv").set_index("name")
        assert len(raw) == 48
        assert raw.seed.nunique() == 8
        assert raw.name.nunique() == 6
        assert not raw.duplicated(["seed", "name"]).any()
        assert raw.groupby("seed").batches_sha.nunique().eq(1).all()
        means = raw.groupby("name")[["mse", "mae"]].mean()
        np.testing.assert_allclose(means, summary.loc[means.index, means.columns], rtol=1e-6)
