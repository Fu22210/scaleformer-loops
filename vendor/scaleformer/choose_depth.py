"""Select one depth per checkpoint using validation MSE, then execute that prefix.

Run at the project root using the 20 Informer-MSA checkpoints. An optional CPU
benchmark times preloaded batches and omits the loader, seeding and scoring.
"""

import argparse
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from exit_probe import Model, batches, configuration, err, score_of

SCALES = [8, 4, 2, 1]


def restore(x, horizon):
    if x.size(1) == horizon:
        return x
    return torch.nn.functional.interpolate(
        x.transpose(1, 2), size=horizon, mode="linear", align_corners=False
    ).transpose(1, 2)


def run_prefix(model, inputs, k):
    original = model.scales
    try:
        model.scales = original[:k]
        return restore(model(*inputs)[-1], model.pred_len)
    finally:
        model.scales = original


def errors(outputs, y):
    return torch.stack([err(restore(x, y.size(1)), y) for x in outputs], dim=1)


def select_depth(validation):
    return int(np.argmin(validation.mean(axis=0))) + 1


def checkpoint(folder, horizon, repeat):
    filename = folder / f"national_illness_InformerMS_{horizon}_adaptive_{repeat}.pth"
    model = Model(configuration(horizon))
    model.load_state_dict(torch.load(filename, map_location="cpu", weights_only=True))
    model.eval()
    assert model.scales == SCALES
    return model


@torch.inference_mode()
def evaluate(folder, dest, horizon, repeat):
    model = checkpoint(folder, horizon, repeat)
    torch.manual_seed(13000 + horizon * 10 + repeat)
    validation, changes = [], []
    for inputs, y in batches(horizon, "val"):
        pred = model(*inputs)
        validation.append(errors(pred, y))
        changes.append(score_of(pred))
    validation = torch.cat(validation).numpy()
    depth = select_depth(validation)
    threshold = torch.quantile(torch.cat(changes), 0.5).item()
    test, selected, executed = [], [], []
    for bi, (inputs, y) in enumerate(batches(horizon, "test")):
        seed = 30000 + 100 * horizon + 10 * repeat + bi
        torch.manual_seed(seed)
        seen = []
        hook = model.encoder.register_forward_pre_hook(
            lambda module, args: seen.append(len(args[0]))
        )
        prefix = run_prefix(model, inputs, depth)
        hook.remove()
        assert seen == [len(y)] * depth
        executed.append(sum(seen))
        selected.append(err(prefix, y))
        torch.manual_seed(seed)
        full = model(*inputs)
        torch.testing.assert_close(prefix, restore(full[depth - 1], horizon))
        test.append(errors(full, y))
    test = torch.cat(test).numpy()
    selected = torch.cat(selected).numpy()
    np.testing.assert_allclose(selected, test[:, depth - 1], atol=2e-6, rtol=2e-6)
    np.savez_compressed(
        dest / f"prefix-{horizon}-{repeat}.npz",
        val=validation,
        test=test,
        k=depth,
        actual=selected,
        calls=sum(executed),
        threshold=threshold,
    )
    print(
        "H",
        horizon,
        "repeat",
        repeat,
        "validation",
        validation.mean(0).round(4),
        "selected",
        depth,
        "test",
        test.mean(0).round(4),
        flush=True,
    )


@torch.inference_mode()
def verify_gate(folder, dest):
    """Match the CPU benchmark with the same seeds, batches and backend."""
    rows = []
    for repeat in range(5):
        model = checkpoint(folder, 24, repeat)
        with np.load(dest / f"prefix-24-{repeat}.npz") as sel:
            threshold, reference = float(sel["threshold"]), sel["test"]
        for bi, (x, y) in enumerate(batches(24, "test")):
            torch.manual_seed(32400 + 10 * repeat + bi)
            seen = []
            hook = model.encoder.register_forward_pre_hook(
                lambda module, args: seen.append(len(args[0]))
            )
            pred, refine, score = model(*x, exit_threshold=threshold)
            hook.remove()
            selected = err(pred, y).numpy()
            assert seen == [32] * 3 + ([int(refine.sum())] if refine.any() else [])
            test = reference[bi * 32 : (bi + 1) * 32]
            np.testing.assert_allclose(
                selected, np.where(refine.numpy(), test[:, 3], test[:, 2]), atol=3e-5, rtol=2e-5
            )
            for i in range(len(y)):
                rows.append(
                    dict(
                        repeat=repeat,
                        window=32 * bi + i + 1,
                        score=float(score[i]),
                        threshold=threshold,
                        steps=3 + int(refine[i]),
                        mse=selected[i],
                    )
                )
    data = pd.DataFrame(rows)
    data.to_csv(dest / "cpu_gate.csv", index=False)
    print("Gate on CPU, step count and MSE", data[["steps", "mse"]].mean(), flush=True)


@torch.inference_mode()
def benchmark(folder, dest, cycles):
    # Balance batch and model effects. Order is independent of observed speed.
    results = []
    rng = np.random.default_rng(2022)
    methods = ["1", "2", "3", "4", "gate"]
    test_batches = list(batches(24, "test"))
    for repeat in range(5):
        model = checkpoint(folder, 24, repeat)
        with np.load(dest / f"prefix-24-{repeat}.npz") as sel:
            threshold = float(sel["threshold"])
            reference = sel["test"]

        def infer(tag, x):
            if tag == "gate":
                return model(*x, exit_threshold=threshold)[0]
            return run_prefix(model, x, int(tag))

        for tag in methods:
            torch.manual_seed(32400 + 10 * repeat)
            infer(tag, test_batches[0][0])
        for cycle in range(cycles):
            for bi, (x, y) in enumerate(test_batches):
                for order, tag in enumerate(rng.permutation(methods)):
                    torch.manual_seed(32400 + 10 * repeat + bi)
                    start = time.perf_counter_ns()
                    pred = infer(tag, x)
                    ms = (time.perf_counter_ns() - start) / 1e6
                    if tag != "gate":
                        np.testing.assert_allclose(
                            err(pred, y).numpy(),
                            reference[bi * 32 : (bi + 1) * 32, int(tag) - 1],
                            atol=2e-5,
                            rtol=2e-5,
                        )
                    results.append(
                        dict(
                            repeat=repeat,
                            cycle=cycle,
                            batch=bi,
                            order=order,
                            policy=tag,
                            size=len(y),
                            ms=ms,
                        )
                    )
        print("Timing repeat", repeat, flush=True)
    table = pd.DataFrame(results)
    table.to_csv(dest / "cpu_times.csv", index=False)
    print(table.groupby("policy").ms.quantile([0.25, 0.5, 0.75]).round(2).unstack(), flush=True)
    cpu = platform.processor()
    if platform.system() == "Darwin":
        cpu = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    (dest / "cpu_info.txt").write_text(
        f"{cpu}, {platform.system()} {platform.release()}\n"
        f"Python {platform.python_version()}, PyTorch {torch.__version__}, threads {torch.get_num_threads()}, NNPACK off\n"
        f"Batch 32, horizon 24, {cycles} rounds, 5 batches, 5 checkpoints, randomized within each block.\n"
        "Wall time covers forward pass and interpolation, with warm-up and preloaded CPU tensors.\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--weights", type=Path, default=Path("reference"))
    cli.add_argument("--out", type=Path, default=Path("evaluation"))
    cli.add_argument("--timing-rounds", type=int, default=0)
    cli.add_argument("--skip-eval", action="store_true")
    cli.add_argument("--verify-gate", action="store_true")
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    os.environ["SF_VARIANT"] = "official"
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    if not args.skip_eval:
        for h in (24, 32, 48, 64):
            for rep in range(5):
                evaluate(args.weights, args.out, h, rep)
    if args.verify_gate:
        verify_gate(args.weights, args.out)
    if args.timing_rounds:
        benchmark(args.weights, args.out, args.timing_rounds)
