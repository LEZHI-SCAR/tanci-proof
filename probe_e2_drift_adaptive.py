# -*- coding: utf-8 -*-
"""探针：漂移感知的候选生成（自适应双相位）。

思路
----
漂移只在**格数 % 7 != 0** 或**行内存在局部异常**时发生。
若能低成本检测「这一行需要第二相位」，就只在这些行加第二相位，
从而把密度从 2.0 拉回接近 1.0。

检测信号（纯文本，不看标注）
---------------------------
  D1 整行格数 % 7 != 0        ⇒ 必然有漂移（184 行，0.54%）
  D2 整行格数 % 7 == 0 但内部有漂移
     —— 漂移量互相抵消（+8 与 −8 抵消），
        纯文本无法从总数看出 ⇒ 这是难点。

对 D2 的处理：用「局部格律一致性」滑动检测 ——
  对每个候选起点 p，检查 [p, p+7) 的 7 个字是否「像韵句」
  —— 但这需要语义，属判定头的活。

⇒ 结论方向：**格律层只做「整行相位 + 必要时加第二相位」**，
   残余的局部漂移交给判定头（它有语义，能判断某个候选是否成立）。

本探针量化：
  P1 双相位无条件            召回 / 密度
  P2 「格数 %7!=0 才加」      召回 / 密度
  P3 「格数 %7!=0 或 行长>某阈值才加」  召回 / 密度
"""
import os
import sys
from collections import Counter

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

import lhm_grid_cands_text as GT
from verify_e2_grid_cands import load_jj


def grid(cells, phase):
    r = (phase - 1) % 7
    return {i for i in range(r, len(cells), 7) if 0 <= i < len(cells)}


def main():
    rows = load_jj()

    schemes = {
        "P1 单相位（基线）":
            lambda c: grid(c, 0),
        "P2 无条件双相位":
            lambda c: grid(c, 0) | grid(c, 1),
        "P3 格数%7!=0 才双相位":
            lambda c: (grid(c, 0) | grid(c, 1)) if len(c) % 7 else grid(c, 0),
        "P4 格数%7!=0 或 长行 才双相位":
            lambda c: (grid(c, 0) | grid(c, 1))
            if (len(c) % 7 or len(c) > 56) else grid(c, 0),
        "P5 格数%7!=0 或 长行 才双相位(±1,±8)":
            lambda c: (grid(c, 0) | grid(c, 1) | grid(c, 8))
            if (len(c) % 7 or len(c) > 56) else grid(c, 0),
    }

    for name, fn in schemes.items():
        n_truth = n_hit = n_cand = 0
        n_rows = 0
        n_extra_rows = 0
        for f, ln, raw, truth in rows:
            s = GT.strip_punct(raw)
            if not s:
                continue
            cells, _ = GT.cells_of(s)
            if len(cells) < 14:
                continue
            n_rows += 1
            cands = fn(cells)
            if len(cands) > len(grid(cells, 0)):
                n_extra_rows += 1
            ts = truth if isinstance(truth, set) else set(truth)
            n_truth += len(ts)
            n_cand += len(cands)
            n_hit += len(cands & ts)
        print("  %-32s 召回 %7.4f%%  密度 %.4f  加相位行 %d/%d"
              % (name, 100.0 * n_hit / max(1, n_truth),
                 n_cand / max(1, n_truth), n_extra_rows, n_rows))


if __name__ == "__main__":
    main()
