"""Inspect a single ILI test window at all four resolutions with a saved checkpoint."""

import argparse
import os
from pathlib import Path

import pandas as pd
import torch
from choose_depth import checkpoint, errors, restore
from exit_probe import batches


@torch.inference_mode()
def predict(folder, horizon, repeat, window):
    """Match the CPU benchmark's batch and random attention sample exactly."""
    model = checkpoint(folder, horizon, repeat)
    batch_index, offset = divmod(window - 1, 32)
    for index, (inputs, target) in enumerate(batches(horizon, "test")):
        if index != batch_index:
            continue
        torch.manual_seed(30000 + 100 * horizon + 10 * repeat + index)
        outputs = model(*inputs)
        mse = errors(outputs, target)[offset].numpy()
        weekly = [restore(pred, horizon)[offset].numpy() for pred in outputs]
        return weekly, mse
    raise ValueError(f"No full test batch contains window {window} at horizon {horizon}.")


def in_original_units(weekly, horizon, window):
    """One row per date and variable. All four columns use the original measurement units."""
    raw = pd.read_csv("dataset/illness/national_illness.csv")
    channels = [c for c in raw if c not in ("date", "OT")] + ["OT"]
    values = raw[channels].to_numpy(dtype=float)
    train = values[: int(0.7 * len(raw))]
    origin = len(raw) - int(0.2 * len(raw)) + window - 1
    future = slice(origin, origin + horizon)
    observed = raw.iloc[future]
    data = {
        "date": observed.date.str[:10].repeat(len(channels)).to_numpy(),
        "channel": channels * horizon,
        "observed": values[future].ravel(),
    }
    for depth, pred in enumerate(weekly, 1):
        data[f"pass_{depth}"] = (pred * train.std(0) + train.mean(0)).ravel()
    return pd.DataFrame(data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights", type=Path, default=Path("reference"))
    cli.add_argument("--horizon", type=int, choices=[24, 32, 48, 64], default=24)
    cli.add_argument("--repeat", type=int, choices=range(5), default=0)
    cli.add_argument("--window", type=int, default=96, help="1-based index in the test split.")
    cli.add_argument("--out", type=Path, default=Path("scratch/prediction.csv"))
    args = cli.parse_args()
    if args.window < 1:
        cli.error("Use a positive window index.")
    os.environ["SF_VARIANT"] = "official"
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    weekly, mse = predict(args.weights, args.horizon, args.repeat, args.window)
    result = in_original_units(weekly, args.horizon, args.window)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print("MSE across the seven standardized channels", mse.round(5))
    print(result.iloc[::7].head(6).round(3).to_string(index=False))
    print(f"All channels saved to {args.out}")
