# Copyright (c) 2019-present, Royal Bank of Canada.
# Copyright (c) 2021 THUML @ Tsinghua University
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#####################################################################################
# Code is based on the Autoformer (https://arxiv.org/pdf/2106.13008.pdf) implementation
# from https://github.com/thuml/Autoformer by THUML @ Tsinghua University
####################################################################################

"""The point-forecast training loop used by all ten model classes."""

from pathlib import Path

import numpy as np
import torch
from data_provider.data_factory import loader
from models import (
    Autoformer,
    AutoformerMS,
    FEDformer,
    FEDformerMS,
    Informer,
    InformerMS,
    Performer,
    PerformerMS,
    Reformer,
    ReformerMS,
)
from robust_loss_pytorch import AdaptiveLossFunction
from torch.nn import functional as F
from torch.optim import Adam
from utils.metrics import metric
from utils.tools import EarlyStopping, adjust_learning_rate

MODELS = {
    "Informer": Informer.Model,
    "InformerMS": InformerMS.Model,
    "Autoformer": Autoformer.Model,
    "AutoformerMS": AutoformerMS.Model,
    "FEDformer": FEDformer.Model,
    "FEDformerMS": FEDformerMS.Model,
    "Performer": Performer.Model,
    "PerformerMS": PerformerMS.Model,
    "Reformer": Reformer.Model,
    "ReformerMS": ReformerMS.Model,
}


def training_loss(predictions, target, scales, adaptive=None):
    """The log records the finest-scale loss. The optimizer sees all supervised scales."""

    def loss(prediction, truth):
        if adaptive is None:
            return F.mse_loss(prediction, truth, reduction="none").mean()
        residuals = (prediction - truth).reshape(-1, 1)
        return adaptive.lossfun(residuals).mean()

    total = loss(predictions[-1], target)
    logged = total.item()
    if len(predictions) > 1:
        for scale, pred in zip(scales[:-1], predictions[:-1], strict=True):
            pooled = F.avg_pool1d(target.transpose(1, 2), scale, scale).transpose(1, 2)
            total = total + loss(pred, pooled) / scale
        total = total / 2
    return total, logged


class Experiment:
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = MODELS[args.model](args).float().to(self.device)
        print("Use CPU" if self.device.type == "cpu" else "Use GPU: cuda:0")
        count = sum(p.numel() for p in self.model.parameters())
        print(f"NUMBER OF PARAMETERS IN MODEL: {args.model}: {count}")

    def forward(self, batch):
        x, y, calendar, future_calendar = [v.float().to(self.device) for v in batch]
        truth = y[:, -self.args.pred_len :]
        known = y[:, : self.args.label_len]
        draft = torch.cat((known, torch.zeros_like(truth)), dim=1)
        outputs = self.model(x, calendar, draft, future_calendar)
        return (outputs if self.args.use_multi_scale else [outputs]), truth

    @torch.no_grad()
    def evaluate(self, batches):
        self.model.eval()
        errors = []
        for batch in batches:
            predictions, target = self.forward(batch)
            errors.append(F.mse_loss(predictions[-1].cpu(), target.cpu()).item())
        self.model.train()
        return np.mean(np.asarray(errors, dtype=np.float32))

    def train(self, setting):
        args = self.args
        train, val, test = [loader(args, split) for split in ("train", "val", "test")]
        folder = Path(args.checkpoints) / setting
        folder.mkdir(parents=True, exist_ok=True)
        stopping = EarlyStopping(patience=args.patience, verbose=True)
        optimizer = Adam(self.model.parameters(), lr=args.learning_rate)
        adaptive = None
        if args.loss == "adaptive":
            adaptive = AdaptiveLossFunction(1, torch.float32, self.device, alpha_hi=3.0)
            loss_optimizer = Adam(adaptive.parameters(), lr=0.001)

        for epoch in range(1, args.train_epochs + 1):
            self.model.train()
            losses = []
            for batch in train:
                optimizer.zero_grad()
                if adaptive is not None:
                    loss_optimizer.zero_grad()
                predictions, target = self.forward(batch)
                loss, logged = training_loss(predictions, target, args.scales, adaptive)
                losses.append(logged)
                loss.backward()
                optimizer.step()
                if adaptive is not None:
                    loss_optimizer.step()

            # Keep the original order of RNG draws. Only validation selects a checkpoint.
            val_mse = self.evaluate(val)
            test_mse = self.evaluate(test)
            print(
                f"Epoch: {epoch}, Steps: {len(train)} | Train Loss: {np.mean(losses):.7f} "
                f"Vali Loss: {val_mse:.7f} Test Loss: {test_mse:.7f}"
            )
            stopping(val_mse, self.model, str(folder))
            if stopping.early_stop:
                break
            adjust_learning_rate(optimizer, epoch, args)

        self.model.load_state_dict(
            torch.load(folder / "checkpoint.pth", map_location=self.device, weights_only=True)
        )

    @torch.no_grad()
    def test(self, setting):
        """Re-evaluate the best checkpoint and retain each resolution for the audit."""
        self.model.eval()
        observations, forecasts = [], []
        for batch in loader(self.args, "test"):
            predictions, target = self.forward(batch)
            forecasts.append([p.cpu().numpy() for p in predictions])
            observations.append(target.cpu().numpy())
        levels = [np.concatenate(arrays) for arrays in zip(*forecasts, strict=True)]
        arrays = {"y": np.concatenate(observations), "pred": levels[-1]}
        if self.args.use_multi_scale:
            arrays.update({f"s{s}": p for s, p in zip(self.args.scales, levels, strict=True)})
        folder = Path("results") / setting
        folder.mkdir(exist_ok=True, parents=True)
        scores = metric(arrays["pred"], arrays["y"])
        print(f"mse:{scores[1]}, mae:{scores[0]}")
        np.savez_compressed(folder / "forecasts.npz", **arrays)
        np.save(folder / "metrics.npy", np.asarray(scores))
