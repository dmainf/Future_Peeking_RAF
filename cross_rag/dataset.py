import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class ForecastDataset(Dataset):
    """
    Sliding-window dataset that returns (x, y, idx) triples.
      x : (seq_len,)  — input context
      y : (pred_len,) — forecast target
      idx: int        — position in the dataset (used for self-exclusion during retrieval)
    """

    ETT_SPLITS = {"train": (0.0, 0.6), "val": (0.6, 0.8), "test": (0.8, 1.0)}
    DEFAULT_SPLITS = {"train": (0.0, 0.7), "val": (0.7, 0.85), "test": (0.85, 1.0)}

    def __init__(
        self,
        path: str,
        target_col: str = "OT",
        seq_len: int = 96,
        pred_len: int = 24,
        stride: int = 1,
        split: str = "train",
    ):
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.stride = stride

        df = pd.read_csv(path)
        if "date" in df.columns:
            df = df.drop(columns=["date"])

        data = df[[target_col]].values.astype(np.float32).squeeze()

        n = len(data)
        ratios = self.ETT_SPLITS if "ETT" in path else self.DEFAULT_SPLITS
        s, e = ratios[split]
        data = data[int(n * s):int(n * e)]

        mean, std = data.mean(), data.std()
        self.data = (data - mean) / (std + 1e-8)

        total = seq_len + pred_len
        self.n_windows = max(0, (len(self.data) - total) // stride + 1)

    def __len__(self):
        return self.n_windows

    def __getitem__(self, idx):
        s = idx * self.stride
        x = torch.tensor(self.data[s: s + self.seq_len], dtype=torch.float32)
        y = torch.tensor(
            self.data[s + self.seq_len: s + self.seq_len + self.pred_len],
            dtype=torch.float32,
        )
        return x, y, idx
