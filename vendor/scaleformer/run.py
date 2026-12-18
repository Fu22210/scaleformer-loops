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

"""Run an isolated training series. See python -m loops.train for the public CLI."""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
from exp.exp_main import MODELS, Experiment


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument(
        "--data_path", required=True, choices=["national_illness.csv", "exchange_rate.csv"]
    )
    parser.add_argument("--loss", choices=["mse", "adaptive"], required=True)
    parser.add_argument("--pred_len", type=int, required=True)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--train_epochs", type=int, default=10)
    parser.add_argument("--itr", type=int, default=5)
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    args = parser.parse_args()
    ili = args.data_path == "national_illness.csv"
    args.root_path = "dataset/illness" if ili else "dataset/exchange_rate"
    args.seq_len, args.label_len = (32, 16) if ili else (96, 48)
    args.enc_in = args.dec_in = args.c_out = 7 if ili else 8
    args.scales = [8, 4, 2, 1] if ili else [16, 8, 4, 2, 1]
    args.use_multi_scale = args.model.endswith("MS")
    args.scale_factor = 2
    args.freq, args.embed = "h", "timeF"
    args.d_model, args.n_heads, args.d_ff = 512, 8, 2048
    args.e_layers, args.d_layers = 2, 1
    args.activation, args.dropout = "gelu", 0.05
    args.output_attention = args.prob_forecasting = False
    args.batch_size, args.patience, args.learning_rate, args.lradj = 32, 3, 1e-4, "type1"
    # Backbone-specific settings used in the published reference code.
    args.factor, args.distil, args.moving_avg = 3, True, 25
    args.bucket_size, args.n_hashes = 4, 4
    args.version, args.base, args.cross_activation = "Wavelets", "legendre", "tanh"
    args.modes, args.mode_select, args.L = 64, "low", 3
    return args


def main():
    args = arguments()
    torch.set_num_threads(int(os.environ.get("TORCH_CPUS", "1")))
    seed = int(os.environ.get("SF_SEED", "2022"))
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    print(args)
    for repeat in range(args.itr):
        setting = f"{Path(args.data_path).stem}_{args.model}_{args.pred_len}_{args.loss}_{repeat}"
        experiment = Experiment(args)
        print(f">>>>>>>start training : {setting}")
        experiment.train(setting)
        experiment.test(setting)
        if os.environ.get("SF_RELEASE_CHECKPOINTS") == "1":
            (args.checkpoints / setting / "checkpoint.pth").unlink()
        del experiment
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
