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

"""Chronological multivariate windows for ILI and Exchange."""

from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset
from utils.timefeatures import time_features


class Dataset_Custom(Dataset):
    """History ends at the origin. The decoder sees a short known prefix and calendar dates."""

    def __init__(self, root_path, flag, size, data_path, freq="h", features="M", timeenc=1):
        if features != "M" or timeenc != 1:
            raise ValueError("This project uses multivariate targets and continuous time features.")
        self.seq_len, self.label_len, self.pred_len = size
        frame = pd.read_csv(Path(root_path) / data_path)
        columns = [c for c in frame if c not in ("date", "OT")] + ["OT"]
        train_end = int(0.7 * len(frame))
        test_start = len(frame) - int(0.2 * len(frame))
        # Context for the first validation or test window belongs to the previous partition.
        start, end = {
            "train": (0, train_end),
            "val": (train_end - self.seq_len, test_start),
            "test": (test_start - self.seq_len, len(frame)),
        }[flag]
        values = frame[columns].values
        scaler = StandardScaler().fit(values[:train_end])
        self.values = scaler.transform(values)[start:end]
        dates = pd.to_datetime(frame.date.values[start:end])
        self.calendar = time_features(dates, freq=freq).T

    def __len__(self):
        return len(self.values) - self.seq_len - self.pred_len + 1

    def __getitem__(self, index):
        origin = index + self.seq_len
        past = slice(index, origin)
        decoder = slice(origin - self.label_len, origin + self.pred_len)
        return self.values[past], self.values[decoder], self.calendar[past], self.calendar[decoder]
