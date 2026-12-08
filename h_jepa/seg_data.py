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


class L1SegmentClipDataset:
    """Variable-length level-1 blocks (and, optionally, a segmented level 2 on top of them).

    `table1` holds, per episode, the env-step indices at which level-1 blocks start (b1[0] = 0).  Each item gives
    `n_frames` consecutive level-1 boundary frames b1[i0] .. b1[i0 + n_frames - 1], the env actions of the block after each
    of those frames (padded to `d1_max`, with `seg_len_level1` the true block lengths), and every other column at the same
    frames.  With `table2` (boundaries in level-1-block units, i.e. indices into b1), items start at level-2 boundaries and
    also carry `seg_len`, the lengths of the next `n2` level-2 segments in level-1 blocks, exactly as SegmentClipDataset does;
    then n_frames = 1 + n2 * d2_max.  Keys follow HDF5Dataset ("<col>_level1")."""

    def __init__(self, base, table1: BoundaryTable, d1_max: int, n_frames: int, table2: BoundaryTable | None = None, d2_max: int = 0, n2: int = 3,
                 table3: BoundaryTable | None = None, d3_max: int = 0, n3: int = 3):
        """With `table3` (boundaries in level-2-segment units, i.e. indices into table2), items start at level-3 boundaries and carry
        `seg_len3`, the lengths of the next `n3` level-3 segments in level-2 segments; `seg_len` then lists the n2 = n3 * d3_max level-2
        segments that any three level-3 segments can span, and n_frames = 1 + n2 * d2_max (Oct 26: random lengths at all three levels)."""
        self.base, self.d1_max, self.n2, self.d2_max = base, int(d1_max), int(n2), int(d2_max)
        self.n3, self.d3_max = int(n3), int(d3_max)
        if table3 is not None: self.n2 = self.n3 * self.d3_max
        self.n_frames = int(n_frames) if table2 is None else 1 + self.n2 * self.d2_max
        self.transform = None
        self.set_tables(table1, table2, table3)

    def set_tables(self, table1: BoundaryTable, table2: BoundaryTable | None = None, table3: BoundaryTable | None = None):
        self.table1, self.table2, self.table3 = table1, table2, table3; items = []
        for ep, b1 in table1.bounds.items():
            T = int(self.base.lengths[ep]); nb = len(b1)                                                  # env steps; number of level-1 boundaries
            if table2 is None:
                for i0 in range(nb):
                    if i0 + self.n_frames < nb and b1[i0 + self.n_frames] <= T: items.append((int(ep), int(i0), -1, -1))   # one extra boundary closes the last block
            elif table3 is None:
                b2 = table2.bounds.get(ep)
                if b2 is None: continue
                for k in range(len(b2) - self.n2):
                    i0 = int(b2[k])
                    if i0 + self.n_frames < nb and b1[i0 + self.n_frames] <= T and b2[k + self.n2] - i0 <= self.n_frames - 1: items.append((int(ep), i0, int(k), -1))
            else:
                b2 = table2.bounds.get(ep); b3 = table3.bounds.get(ep)
                if b2 is None or b3 is None: continue
                for k3 in range(len(b3) - self.n3):
                    k = int(b3[k3])                                                                        # first level-2 segment of the item
                    if k + self.n2 >= len(b2): continue
                    i0 = int(b2[k])
                    if i0 + self.n_frames < nb and b1[i0 + self.n_frames] <= T and b2[k + self.n2] - i0 <= self.n_frames - 1 and b3[k3 + self.n3] - k <= self.n2:
                        items.append((int(ep), i0, k, int(k3)))
        self.items = items

    # the pieces of the base dataset that the normalizer / rule passes read
    @property
    def table(self): return self.table2 if self.table2 is not None else self.table1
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
        ep, i0, k2, k3 = self.items[idx]; b1 = self.table1.bounds[ep]; nf = self.n_frames
        fr = b1[i0 : i0 + nf]; end = int(b1[i0 + nf]); start = int(fr[0])
        window = self.base._load_slice(ep, start, end, frameskip=1, apply_transform=False)                 # every env step of the span
        if self.transform: window = self.transform(window)
        pos = torch.as_tensor(fr - start, dtype=torch.long)
        out = {}
        for col, v in window.items():
            if not torch.is_tensor(v): continue
            if col == "action":
                a = v; L = self.d1_max; chunks = a.new_zeros(nf, L, a.shape[-1]); lens = torch.zeros(nf, dtype=torch.long)
                for j in range(nf):
                    s, e = int(b1[i0 + j]) - start, int(b1[i0 + j + 1]) - start; n = min(e - s, L)
                    chunks[j, :n] = a[s : s + n]; lens[j] = n
                out["action_level1"] = chunks; out["seg_len_level1"] = lens
            else:
                out[f"{col}_level1"] = v.index_select(0, pos)
        if self.table2 is not None:
            b2 = self.table2.bounds[ep]
            out["seg_len"] = torch.tensor([int(b2[k2 + j + 1] - b2[k2 + j]) for j in range(self.n2)], dtype=torch.long)
        if self.table3 is not None:
            b3 = self.table3.bounds[ep]
            out["seg_len3"] = torch.tensor([int(b3[k3 + j + 1] - b3[k3 + j]) for j in range(self.n3)], dtype=torch.long)
        return out


def level1_table(mode, n_env_steps: dict, hist=None, stride=5, seed=0) -> BoundaryTable:
    """Level-1 block boundaries in env steps: 'fixed' every `stride` steps or 'random' lengths from `hist`."""
    if mode == "fixed": return BoundaryTable.fixed(n_env_steps, int(stride))
    if mode == "random": return BoundaryTable.random_lengths(n_env_steps, dict(hist), int(seed))
    raise ValueError(f"level-1 segmentation supports fixed and random tables, got {mode}")


def level2_table_over_blocks(mode, table1: BoundaryTable, hist=None, stride=2, seed=0) -> BoundaryTable:
    """Level-2 boundaries in level-1-block units on top of `table1` (unit k = boundary index k of table1)."""
    n_units = {ep: len(b1) for ep, b1 in table1.bounds.items()}
    if mode == "fixed": return BoundaryTable.fixed(n_units, int(stride))
    if mode == "random": return BoundaryTable.random_lengths(n_units, dict(hist), int(seed))
    raise ValueError(f"level-2 segmentation on a segmented level 1 supports fixed and random tables, got {mode}")


def table_over_units(mode, lower: BoundaryTable, hist=None, stride=2, seed=0) -> BoundaryTable:
    """Boundaries of one level in units of the level below's segments (unit k = boundary index k of `lower`); level 3 over level 2."""
    return level2_table_over_blocks(mode, lower, hist, stride, seed)
