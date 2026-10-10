"""Segment training samples: a fixed level-1 span starting at a boundary, plus the lengths of the next three segments.

Each item is (episode, k): level-1 frames b_k .. b_k + span - 1 (span = 1 + 3 * d_max, so that three segments of any length
fit), with `seg_len` = (b_{k+1} - b_k, b_{k+2} - b_{k+1}, b_{k+3} - b_{k+2}).  Level 2 picks its four states at the cumulative
boundaries and pools the actions of each segment (padded to d_max, masked); level 1 trains on a random crop of the span
exactly as it does on the paper's clips.  Keys follow HDF5Dataset ("<col>_level1")."""
from __future__ import annotations

import numpy as np
import torch

from segmentation import BoundaryTable


class SegmentClipDataset:
    def __init__(self, base, table: BoundaryTable, d_max: int, n_segments: int = 3, level_stride: int = 1):
        self.base, self.d_max, self.n_segments, self.level_stride = base, int(d_max), int(n_segments), int(level_stride)   # table units -> level-1 steps
        self.span = 1 + self.n_segments * self.d_max
        self.transform = None
        self.set_table(table)

    def set_table(self, table: BoundaryTable):
        self.table = table; fs = self.base.level1["frameskip"]; items = []
        for ep, b in table.bounds.items():
            T = (int(self.base.lengths[ep]) // fs - 1) // self.level_stride + 1                       # episode length in table units
            for k in range(len(b) - self.n_segments):
                if b[k] + self.span <= T:
                    items.append((int(ep), int(k)))
        self.items = items

    @property
    def level1(self): return self.base.level1
    @property
    def lengths(self): return self.base.lengths
    @property
    def column_names(self): return self.base.column_names
    def get_col_data(self, col): return self.base.get_col_data(col)
    def load_chunk(self, *a, **k): return self.base.load_chunk(*a, **k)

    def __len__(self): return len(self.items)

    def __getitem__(self, idx):
        ep, k = self.items[idx]; b = self.table.bounds[ep]; fs = self.base.level1["frameskip"]; ls = self.level_stride
        start = int(b[k]) * ls; n1 = (self.span - 1) * ls + 1                                            # level-1 steps covering span table units
        self.base.transform = self.transform
        steps = self.base._load_slice(ep, start * fs, (start + n1) * fs, frameskip=fs, apply_transform=False)
        steps["action"] = steps["action"].reshape(n1, fs, -1)
        if self.transform: steps = self.transform(steps)
        steps["action"] = steps["action"].reshape(n1, -1)
        out = {f"{col}_level1": v for col, v in steps.items()}
        out["seg_len"] = torch.tensor([int(b[k + j + 1] - b[k + j]) for j in range(self.n_segments)], dtype=torch.long)
        return out
