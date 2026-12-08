# -*- coding: utf-8 -*-
"""探针：如何处理「行内相位漂移」（原书串列/衍字/缺字导致）。

现象
----
《榴花梦》晋江版：0.033% 的韵句不是 7 格（n_slot ∈ {2,4,5,6,8,14,15}），
集中在 70 / 33,844 行（0.21%）。
一旦行内出现一个 8/14/15 格的韵句，**其后所有格位偏移**，
纯文本候选生成器（单一相位）就会在行后半段整体错位。

候选方案
--------
  S1 单相位            基线
  S2 双相位            相位 0 + 相位 1（或由行内格数推出的漂移相位）
  S3 「格数自适应」    从行尾倒推相位（行尾通常对齐，因为版式从行首起排）
  S4 「多相位并集」    相位 0..6 全取（密度会爆）

评估口径：召回率 + 候选密度 + **判定头需要消化的假阳性数**
（判定头每行要判的候选数 ≈ 密度 × 真值数；密度 1.0 最理想）
"""
import os
import re
import sys
import json
from collections import Counter, defaultdict

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

import lhm_grid_cands_text as GT
from verify_e2_grid_cands import load_jj


def cands_single(cells, phase):
    r = (phase - 1) % 7
    n = len(cells)
    return [i for i in range(r, n, 7) if 0 <= i < n]


def cands_drift(cells, phase, drift):
    """相位 0 + 漂移后的第二相位（漂移量可正可负）。"""
    a = cands_single(cells, phase)
    b = cands_single(cells, phase + drift)
    return sorted(set(a) | set(b))


def main():
    rows = load_jj()
    print("行数 %d" % len(rows))

    variants = {
        "S1 单相位": lambda c: cands_single(c, 0),
        "S2 双相位±1": lambda c: cands_drift(c, 0, 1),
        "S3 双相位±8": lambda c: cands_drift(c, 0, 8),
        "S4 双相位±1,±8": lambda c: sorted(set(cands_drift(c, 0, 1))
                                           | set(cands_drift(c, 0, 8))),
        "S5 全相位0..6": lambda c: sorted({i for p in range(7)
                                           for i in cands_single(c, p)}),
    }

    for name, fn in variants.items():
        n_truth = n_hit = n_cand = 0
        n_rows = 0
        for f, ln, raw, truth in rows:
            s = GT.strip_punct(raw)
            if not s:
                continue
            cells, _n = GT.cells_of(s)
            if len(cells) < 14 or len(cells) % 7 != 0:
                continue
            n_rows += 1
            cands = set(fn(cells))
            ts = truth if isinstance(truth, set) else set(truth)
            n_truth += len(ts)
            n_cand += len(cands)
            n_hit += len(cands & ts)
        print("  %-16s 召回 %7.4f%%   密度 %.4f   （行 %d）"
              % (name, 100.0 * n_hit / max(1, n_truth),
                 n_cand / max(1, n_truth), n_rows))


if __name__ == "__main__":
    main()
