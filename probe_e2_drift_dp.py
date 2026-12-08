# -*- coding: utf-8 -*-
"""探针：能否在**纯文本**里检测行内相位漂移点？

漂移源（原书讹误）
------------------
  · 串列：两个韵句并成一句（n_slot = 14/15）→ 偏移 +7/+8
  · 衍字：某韵句多一字（n_slot = 8）      → 偏移 +1
  · 缺字：某韵句少一字（n_slot = 5/6）    → 偏移 −1/−2
一旦发生，其后所有格位整体平移 ⇒ 单相位候选在该行后半段全错。

检测思路（不用标注）
--------------------
行尾通常对齐（版式从行首起排，末尾的漂移是历史累积）。
⇒ 用「从行尾倒推」与「从行首正推」两条相位线，
   取**交点**作为漂移点：两条线一致的部分是可信段。

但更稳的做法是 **DP**：把行切成若干「相位一致的块」，
每块相位可独立选择（0..6），块长必须是 7 的倍数。
DP 目标：使块数最少（块数少 = 漂移少）。
⇒ 这是「用最少的相位断点解释整行」的经典分段问题。

⚠️ 但要注意：DP 的最优解可能与真值不一致（一个 7 倍数行，
   可以用 1 块（相位 0）解释，也可以用 7 块解释 —— 前者更优）。
   所以 DP 只在**行内格数 % 7 != 0** 时才需要（此时必然有漂移）。
"""
import os
import re
import sys
import json
from collections import Counter

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

import lhm_grid_cands_text as GT
from verify_e2_grid_cands import load_jj


def dp_phase_blocks(n, step=7, max_phase=7):
    """把 n 个格位切成若干「相位一致的块」，块长为 step 的倍数。

    返回 (块列表, 块数)。块 = (start, phase, length)
    DP：dp[i] = 覆盖前 i 格的最小块数。
    块可从位置 i 开始，长度为 k*step（k ≥ 1），块内相位由起点决定。
    ⇒ 实际上「块」= 一段连续的 7 的倍数长度，相位可独立选。
    """
    INF = 10 ** 9
    dp = [INF] * (n + 1)
    prev = [None] * (n + 1)
    dp[0] = 0
    for i in range(n):
        if dp[i] == INF:
            continue
        for k in range(1, (n - i) // step + 1):
            j = i + k * step
            if dp[i] + 1 < dp[j]:
                dp[j] = dp[i] + 1
                prev[j] = (i, k)
    if dp[n] == INF:
        return None, INF
    blocks = []
    j = n
    while j > 0:
        i, k = prev[j]
        blocks.append((i, i % step, j - i))
        j = i
    blocks.reverse()
    return blocks, dp[n]


def cands_dp(cells, step=7):
    """DP 分块 + 每块独立相位 → 候选集合（格位下标）。

    块的相位：块内第一个 verse 的起始偏移 % step。
    块长 = k*step ⇒ 块内 verse 末字在 (块首 + step-1) mod step 处。
    """
    n = len(cells)
    blocks, nb = dp_phase_blocks(n, step)
    if blocks is None:
        return [], 0
    cands = []
    for start, phase, length in blocks:
        r = (phase - 1) % step
        cands.extend(range(start + r, start + length, step))
    return sorted(c for c in cands if 0 <= c < n), nb


def main():
    rows = load_jj()

    print("【A】DP 分块的块数分布（仅对格数 % 7 != 0 的行走 DP）")
    n_drift = 0
    blk_dist = Counter()
    for f, ln, raw, truth in rows:
        s = GT.strip_punct(raw)
        if not s:
            continue
        cells, _ = GT.cells_of(s)
        if len(cells) % 7 == 0:
            continue
        n_drift += 1
        _b, nb = dp_phase_blocks(len(cells))
        blk_dist[nb] += 1
    print("   格数非 7 倍数的行：%d" % n_drift)
    print("   DP 块数分布：%s" % dict(sorted(blk_dist.items())[:10]))

    print("\n【B】候选召回对比（对所有格数 %7==0 的行）")
    n_truth = n_hit1 = n_hit2 = n_cand1 = n_cand2 = 0
    n_dp_rows = 0
    for f, ln, raw, truth in rows:
        s = GT.strip_punct(raw)
        if not s:
            continue
        cells, _ = GT.cells_of(s)
        if len(cells) < 14 or len(cells) % 7 != 0:
            continue
        ts = truth if isinstance(truth, set) else set(truth)
        # S1 单相位
        r = (0 - 1) % 7
        c1 = {i for i in range(r, len(cells), 7)}
        # DP 分块
        c2, nb = cands_dp(cells)
        if nb > 1:
            n_dp_rows += 1
        n_truth += len(ts)
        n_hit1 += len(c1 & ts)
        n_hit2 += len(set(c2) & ts)
        n_cand1 += len(c1)
        n_cand2 += len(c2)
    print("   S1 单相位  召回 %7.4f%%   密度 %.4f"
          % (100.0 * n_hit1 / max(1, n_truth), n_cand1 / max(1, n_truth)))
    print("   DP 分块    召回 %7.4f%%   密度 %.4f   （DP 给出多块的行 %d）"
          % (100.0 * n_hit2 / max(1, n_truth), n_cand2 / max(1, n_truth),
             n_dp_rows))


if __name__ == "__main__":
    main()
