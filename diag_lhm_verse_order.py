# -*- coding: utf-8 -*-
"""诊断：誊印本 ↔ 1998 版 的**行级**对应关系。

问题背景
--------
字符级 DP 在卷一的命中上限只有 0.318，远低于理论值。抽查发现：
誊印列『丰肯输感妹女郎』对应 1998 句『岂肯输威妹女郎』（OCR 讹字），
但其前后列的对应关系出现**成对互换**。
所以必须先搞清：两边的韵文行序是否一致？

做法
----
把 1998 的韵句与誊印的 7 字列都当成「行」，
用行级 Needleman-Wunsch 对齐（行对得分 = 字符 LCS 相似度），
直接观察映射是单调的、还是成对互换的。
"""
import os
import sys
import json
import argparse
import collections

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import lhm_align_sent as L


def lcs(a, b):
    """字符级 LCS 长度（短串，朴素 DP）。"""
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0
    prev = [0] * (lb + 1)
    for i in range(1, la + 1):
        cur = [0] * (lb + 1)
        ai = a[i - 1]
        for j in range(1, lb + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = max(prev[j], cur[j - 1])
        prev = cur
    return prev[lb]


def nw_pairs(S, gap):
    """S[i][j] = 行 i 与行 j 的相似度；返回对齐对。

    **注意**：行内水平转移 F[i][j] = F[i][j-1] + gap 会造成串行依赖，
    若直接读 F[i,:-1] 拿到的是尚未计算的 -1e18，会让 DP 根本无法横向走。
    这里用「gap 为常数 ⇒ X[j] = F[i][j] - j*gap ⇒ 前缀最大值」一次算完。
    """
    n, m = S.shape
    F = np.full((n + 1, m + 1), -1e18, dtype=np.float32)
    ptr = np.zeros((n + 1, m + 1), dtype=np.int8)
    F[0, 0] = 0.0
    F[0, 1:] = np.arange(1, m + 1) * gap
    ptr[0, 1:] = 2
    F[1:, 0] = np.arange(1, n + 1) * gap
    ptr[1:, 0] = 1
    jj = np.arange(1, m + 1, dtype=np.float32)
    for i in range(1, n + 1):
        diag = F[i - 1, :-1] + S[i - 1]
        up = F[i - 1, 1:] + gap
        cand = np.maximum(diag, up)
        X = np.maximum.accumulate(cand - jj * gap)
        best = (X + jj * gap).astype(np.float32)
        F[i, 1:] = best
        p = np.where(diag >= best, 0, np.where(up >= best, 1, 2))
        ptr[i, 1:] = p.astype(np.int8)
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ptr[i, j] == 0:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or ptr[i, j] == 1):
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vol", type=int, default=1)
    ap.add_argument("--start", type=int, default=36)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--pad", type=int, default=14)
    ap.add_argument("--col", type=int, default=1030)
    args = ap.parse_args()

    sents = L.load_v98_sentences()
    cols = L.load_teng_cols()
    vol = collections.defaultdict(list)
    for i, s in enumerate(sents):
        vol[s[0]].append(i)
    sidxs = vol[args.vol]
    a = args.start
    b = min(len(sidxs), a + args.n)
    V = [sents[p][1] for p in sidxs[a:b]]

    c0 = args.col
    c1 = min(len(cols), c0 + args.n + args.pad)
    T = [cols[c][0] for c in range(c0, c1)]

    print("1998 侧（卷%d 句%d..%d）：" % (args.vol, a, b))
    for i, t in enumerate(V):
        print("   V%2d | %s" % (a + i, t))
    print()
    print("誊印 侧（列%d..%d）：" % (c0, c1))
    for j, t in enumerate(T):
        print("   T%3d | %s" % (c0 + j, t))
    print()

    S = np.zeros((len(V), len(T)), dtype=np.float32)
    for i, x in enumerate(V):
        for j, y in enumerate(T):
            S[i, j] = lcs(x, y) / max(len(x), len(y))
    pairs = nw_pairs(S, gap=-0.45)
    print("行级对齐结果（V行 -> T列）：")
    for i, j in pairs:
        mark = "  " if S[i, j] >= 0.5 else "!!"
        print("  %s V%-4d %-8s -> T%-4d %-8s  sim=%.2f"
              % (mark, a + i, V[i], c0 + j, T[j], S[i, j]))
    hit = sum(1 for i, j in pairs if S[i, j] >= 0.5)
    print("\n行级命中率：%d/%d = %.1f%%"
          % (hit, len(V), 100.0 * hit / max(1, len(V))))


if __name__ == "__main__":
    main()
