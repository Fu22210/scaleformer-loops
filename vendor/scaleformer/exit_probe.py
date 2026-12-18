"""Validation-calibrated early exit. Run from the project directory, on CPU."""

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from data_provider.data_loader import Dataset_Custom
from models.InformerMS import Model
from torch.utils.data import DataLoader


def configuration(horizon):
    return SimpleNamespace(
        pred_len=horizon,
        output_attention=False,
        prob_forecasting=False,
        c_out=7,
        enc_in=7,
        dec_in=7,
        d_model=512,
        embed="timeF",
        freq="h",
        dropout=0.05,
        factor=3,
        n_heads=8,
        d_ff=2048,
        activation="gelu",
        e_layers=2,
        d_layers=1,
        distil=True,
        scale_factor=2,
        scales=[8, 4, 2, 1],
    )


def batches(horizon, flag):
    data = Dataset_Custom(
        root_path="dataset/illness/",
        data_path="national_illness.csv",
        flag=flag,
        size=[32, 16, horizon],
        features="M",
        timeenc=1,
        freq="h",
    )
    # Validation uses all windows in order. Test follows the original full batches.
    for x, y, mx, my in DataLoader(data, batch_size=32, shuffle=False, drop_last=flag == "test"):
        dec = torch.cat([y[:, :16], torch.zeros_like(y[:, 16:])], dim=1)
        yield (x.float(), mx.float(), dec.float(), my.float()), y[:, 16:].float()


def interpolate(p):
    return torch.nn.functional.interpolate(
        p.transpose(1, 2), scale_factor=2, mode="linear", align_corners=False
    ).transpose(1, 2)


def score_of(outputs):
    return (outputs[-2] - interpolate(outputs[-3])).square().mean((1, 2)).sqrt()


def err(p, y):
    return (p - y).square().mean((1, 2))


@torch.inference_mode()
def evaluate(h, rep, checkpoint, out):
    model = Model(configuration(h))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    torch.manual_seed(13000 + h * 10 + rep)
    val = torch.cat([score_of(model(*inputs)) for inputs, _ in batches(h, "val")])
    threshold = torch.quantile(val, 0.50).item()
    arrays = []
    counts = []
    for bi, (inputs, y) in enumerate(batches(h, "test")):
        # ProbSparse samples key positions even in eval mode. Match them within a pair.
        seed = 30000 + 100 * h + 10 * rep + bi
        torch.manual_seed(seed)
        ref = model(*inputs)
        coarse, full = interpolate(ref[-2]), ref[-1]
        torch.manual_seed(seed)
        observed = []
        hook = model.encoder.register_forward_pre_hook(
            lambda module, args: observed.append(len(args[0]))
        )
        routed, refine, score = model(*inputs, exit_threshold=threshold)
        hook.remove()
        assert observed == [len(y)] * 3 + ([int(refine.sum())] if refine.any() else []), observed
        counts.append(sum(observed))
        torch.testing.assert_close(score, score_of(ref))
        torch.testing.assert_close(
            routed, torch.where(refine[:, None, None], full, coarse), atol=3e-5, rtol=2e-5
        )
        arrays.append(
            torch.stack([score, refine.float(), err(coarse, y), err(full, y), err(routed, y)], 1)
        )
    records = torch.cat(arrays).numpy()
    np.savez_compressed(
        out,
        val_score=val.numpy(),
        threshold=threshold,
        score=records[:, 0],
        refine=records[:, 1].astype(bool),
        mse3=records[:, 2],
        mse4=records[:, 3],
        routed=records[:, 4],
        calls=np.sum(counts),
    )
    print(
        h,
        rep,
        "n",
        len(records),
        "threshold",
        threshold,
        "refine",
        records[:, 1].mean(),
        "MSE 3, 4, gate",
        records[:, 2:].mean(0),
        "encoder samples",
        sum(counts),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=Path("reference"))
    parser.add_argument("--out", type=Path, default=Path("diagnostics"))
    parser.add_argument("--horizon", type=int, nargs="+", default=[24, 32, 48, 64])
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    os.environ["SF_VARIANT"] = "official"
    for h in args.horizon:
        for i in range(5):
            out = args.out / f"gate-{h}-{i}.npz"
            weight = args.weights / f"national_illness_InformerMS_{h}_adaptive_{i}.pth"
            if not out.exists() and weight.is_file():
                evaluate(h, i, weight, out)
