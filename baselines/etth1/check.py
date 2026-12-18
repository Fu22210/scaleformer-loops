"""Проверка окон, общих весов и воспроизведение прогнозов из локальных весов."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from model import CONTROLS, DATA_SHA, MAIN, SEEDS, ForecastModel, read_data
from schemes import PARTIAL
from train import INTERVAL, batches, predict


def check(folder, seeds=SEEDS, models=MAIN + CONTROLS):
    torch.set_num_threads(1)
    tr, va, te, dates, scale = read_data()
    assert [len(x[0]) for x in (tr, va, te)] == [8521, 120, 120]
    assert (dates.hour == 0).all()
    assert torch.equal(va[0][0], torch.cat([tr[0][-1, 24:], tr[1][-1]]))
    assert torch.equal(te[0][0], torch.cat([va[0][-1, 24:], va[1][-1]]))
    assert torch.equal(te[0][1:, -24:], te[1][:-1])
    counts = {}
    for seed in seeds:
        steps = json.loads((folder / f"{models[0]}_{seed}" / "metrics.json").read_text())["steps"]
        order = batches(seed, len(tr[0]), steps)
        fingerprint = hashlib.sha256(order.numpy().tobytes()).hexdigest()
        for name in models:
            run = folder / f"{name}_{seed}"
            meta = json.loads((run / "metrics.json").read_text())
            assert (meta["name"], meta["seed"], meta["data_sha"]) == (name, seed, DATA_SHA)
            assert meta["batches_sha"] == fingerprint
            torch.manual_seed(seed)
            m = ForecastModel(name, scale)
            assert list(m.factors) == meta["factors"]
            weights = list(m.blocks[0].parameters())
            if name == models[0]:
                ref = [v.detach().clone() for v in weights]
            elif name != "untied_small":
                assert all(torch.equal(v, q) for v, q in zip(weights, ref))
            assert len({b.past.weight.data_ptr() for b in m.blocks}) == len(m.blocks)
            assert sum(p.numel() for p in m.parameters()) == meta["n_params"]
            counts[name] = meta["n_params"]
            state = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
            m.load_state_dict(state)
            vs = predict(m, va)[-1]
            assert abs(float((vs - va[1]).abs().mean()) - meta["best_val"]) < 2e-6
            used = []
            hooks = [
                b.register_forward_hook(lambda b, args, y: used.append(id(b))) for b in m.blocks
            ]
            saved = np.load(run / "predictions.npz", allow_pickle=False)
            out = predict(m, te)
            for hook in hooks:
                hook.remove()
            assert used == [id(m.blocks[i]) for i in m.order]
            assert len(set(used)) == len(m.blocks)
            if name in PARTIAL:
                for i, block in enumerate(used):
                    for j, other in enumerate(used):
                        assert (block == other) == (name[i] == name[j])
            assert np.array_equal(saved["y"], te[1].numpy())
            assert np.array_equal(saved["dates"], dates.strftime("%Y-%m-%d").to_numpy())
            assert saved["checks"].shape == (steps // INTERVAL, 3)
            assert len(saved["train_loss"]) == steps and np.isfinite(saved["train_loss"]).all()
            assert int(saved["checks"][saved["checks"][:, 2].argmin(), 0]) == meta["best_step"]
            for k, (p, s) in enumerate(zip(out, m.factors), 1):
                assert tuple(p.shape) == (120, 24 // s)
                np.testing.assert_allclose(p.numpy(), saved[f"step_{k}"], atol=1e-5, rtol=2e-6)
            if name == "shared":
                cut = predict(m, te, cut=True)
                np.testing.assert_allclose(cut[-1].numpy(), saved["cut"], atol=1e-5, rtol=2e-6)
                assert torch.equal(cut[0], out[0]) and not torch.equal(cut[-1], out[-1])
            err = out[-1] - te[1]
            assert abs(float(err.abs().mean()) - meta["mae"]) < 2e-6
            assert abs(float(err.square().mean()) - meta["mse"]) < 2e-6
            saved.close()
    print("Проверено сетей", len(seeds) * len(models))
    print("Число параметров", counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--main-only", action="store_true")
    group.add_argument("--partitions", action="store_true")
    args = parser.parse_args()
    models = PARTIAL if args.partitions else MAIN if args.main_only else MAIN + CONTROLS
    check(args.out, args.seeds, models)
