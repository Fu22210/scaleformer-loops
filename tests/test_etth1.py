from itertools import product

import numpy as np
import pandas as pd
import pytest
from schemes import PARTITIONS, block_order, choose, model_name
from transfer_report import ROOT, build, training

TABLES = ROOT / "tables"


def test_each_weight_partition_occurs_once():
    # The same assignment with renamed blocks is one architecture.
    exhaustive = {block_order(p) for p in product("ABCD", repeat=4)}
    listed = {block_order(p) for p in PARTITIONS}
    assert listed == exhaustive
    assert len(listed) == len(PARTITIONS) == 15
    assert all(order[-1] == 0 for order in listed)
    assert block_order("ABAB") == (1, 0, 1, 0)


def test_partial_runs_have_the_same_training_budget_and_batches():
    all_runs = training(TABLES)
    assert len(all_runs) == 200
    patterns = [model_name(p) for p in PARTITIONS]
    grid = all_runs[(all_runs.steps == 600) & all_runs.name.isin(patterns)]
    assert len(grid) == 120
    assert grid.groupby("seed").name.nunique().tolist() == [15] * 8
    for pattern in PARTITIONS:
        rows = grid[grid.name == model_name(pattern)]
        assert rows.n_params.eq(5809 * len(set(pattern))).all()
    pd.testing.assert_frame_equal(choose(grid), choose(grid[["name", "best_val"]]))


def test_transfer_tables_rebuild_from_daily_errors():
    daily = pd.read_csv(TABLES / "future-daily.csv.gz")
    times = pd.to_datetime(daily.date.unique())
    expected = pd.date_range("2018-02-21", periods=125, freq="D")
    assert pd.DatetimeIndex(times).equals(expected)
    assert len(daily) == 25_000
    assert daily.depth.between(1, 4).all()
    fixed = daily[daily.name.isin(["direct", "no_feedback"])]
    for mode in ("zero_draft", "new_center", "cut"):
        np.testing.assert_allclose(fixed[mode], fixed.full, atol=1e-6)
    for name, result in build(training(TABLES), daily):
        saved = pd.read_csv(TABLES / f"{name}.csv")
        pd.testing.assert_frame_equal(result, saved, check_dtype=False, atol=1e-8, rtol=1e-7)


def test_partition_forward_calls_exactly_the_intended_blocks():
    torch = pytest.importorskip("torch")
    from model import ForecastModel

    torch.set_num_threads(1)
    x = torch.linspace(0, 1, 192).reshape(2, 96)
    for pattern in PARTITIONS:
        net = ForecastModel(model_name(pattern), scale=1.0).eval()
        calls = []
        for block in net.blocks:
            block.register_forward_pre_hook(lambda module, args: calls.append(id(module)))
        with torch.no_grad():
            forecasts = net(x, torch.zeros(2, dtype=torch.long))
        assert [p.shape[-1] for p in forecasts] == [3, 6, 12, 24]
        assert len(calls) == 4
        for i, j in product(range(4), repeat=2):
            assert (calls[i] == calls[j]) == (pattern[i] == pattern[j])


def test_last_only_is_one_call_and_reproduces_zero_feedback():
    torch = pytest.importorskip("torch")
    from model import ForecastModel

    torch.set_num_threads(1)
    x = torch.linspace(1, 2, 384).reshape(4, 96)
    hours = torch.tensor([0, 6, 12, 18])
    for pattern in PARTITIONS:
        net = ForecastModel(model_name(pattern), scale=2.3).eval()
        calls = []
        for block in net.blocks:
            block.register_forward_pre_hook(lambda module, args: calls.append(id(module)))
        with torch.inference_mode():
            reference = net(x, hours, cut=True)[-1]
            assert len(calls) == 4
            calls.clear()
            shortcut = net.last_only(x, hours)
        assert calls == [id(net.blocks[0])]
        torch.testing.assert_close(shortcut, reference, rtol=0, atol=0)
