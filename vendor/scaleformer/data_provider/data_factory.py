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

"""Preserve training-time shuffle and tail behavior from the original experiment."""

from torch.utils.data import DataLoader

from data_provider.data_loader import Dataset_Custom


def loader(args, split):
    data = Dataset_Custom(
        root_path=args.root_path,
        data_path=args.data_path,
        flag=split,
        size=[args.seq_len, args.label_len, args.pred_len],
        freq=args.freq,
    )
    return DataLoader(
        data,
        batch_size=args.batch_size,
        shuffle=split != "test",
        num_workers=args.num_workers,
        drop_last=True,
    )
