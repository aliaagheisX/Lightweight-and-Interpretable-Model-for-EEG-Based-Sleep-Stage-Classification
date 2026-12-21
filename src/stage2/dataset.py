# Written by Claude Opus 5.5 (claude-opus-5-5). User prompts: "let's write two scripts and dataset for now" (Stage 2 =
# paper Fig. 2: k consecutive epochs of one night -> FC 5 for the centre epoch; pad edge | zeros | skip);
# "I dont like utils be outside just add it inside ChunckDataset with static method and use it"
import numpy as np
import torch
from torch.utils.data import Dataset


class ChunkDataset(Dataset):
    """Item = up to chunk_len consecutive rows of ONE night (window centres), for fine-tuning: the loop runs Stage 1
    once on the epochs those windows need, then builds every window from those features.
    Static methods build the k-epoch windows; the frozen script uses them too."""

    def __init__(self, night, rows, chunk_len):
        rows = np.asarray(rows)
        breaks = np.flatnonzero((np.diff(rows) != 1) | (night[rows[1:]] != night[rows[:-1]])) + 1
        self.chunks = [c[i:i + chunk_len] for c in np.split(rows, breaks) for i in range(0, len(c), chunk_len)]

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, i):
        return torch.as_tensor(self.chunks[i])

    @staticmethod
    def window_index(night, k, pad):
        """-> idx (N, k) row of each window position, full (N,) window lies inside the night.
        Each night must be one contiguous run of rows in time order (preprocess + subset keep this).
        pad: edge -> out-of-night positions repeat the first/last epoch; zeros -> -1 (gather_windows maps it to a
        zero vector); skip -> like edge, but only `full` rows get a Stage-2 prediction (the rest keep Stage 1)."""
        starts = np.flatnonzero(np.r_[True, night[1:] != night[:-1]])
        assert len(starts) == len(np.unique(night)), "a night is split into several runs of rows"
        ends, h = np.r_[starts[1:], len(night)], k // 2
        idx, full = np.empty((len(night), k), dtype=np.int64), np.empty(len(night), dtype=bool)
        for start, end in zip(starts, ends):
            pos = np.arange(end - start)[:, None] + np.arange(-h, h + 1)  # window positions inside this night
            inside = (pos >= 0) & (pos < end - start)
            full[start:end] = inside.all(1)
            idx[start:end] = start + np.clip(pos, 0, end - start - 1)
            if pad == "zeros":
                idx[start:end][~inside] = -1
        return torch.as_tensor(idx), torch.as_tensor(full)

    @staticmethod
    def gather_windows(feats, idx):
        """feats (N, D), idx (B, k) with -1 = zero vector -> (B, k*D)."""
        feats = torch.cat([feats, feats.new_zeros(1, feats.shape[1])])  # row -1 = zeros
        return feats[idx].flatten(1)
