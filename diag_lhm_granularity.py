# -*- coding: utf-8 -*-
"""诊断：誊印侧对齐单元的粒度试验。

背景
----
誊印侧一行 = 1~3 个 1998 韵句（OCR 常把 2~3 句并成一列，长度 13/14/20/21）。
直接拿「整行」去对「韵句」必然对不齐。

本脚本量化三种粒度下的命中率与局部连续性：
  A. 整行 vs 韵句        （旧粒度）
  B. 7 字格律切块 vs 韵句（新粒度）
  C. 7 字切块 vs 韵句（滑动窗口贪心）

指标
----
  命中率   匹配分 >= 0.55 的块占比
  局部率   相邻匹配下标差在 [0,4] 的占比
  距中位   相邻匹配下标差的中位数（正确时应为 1）
"""
import os
import re
import sys
import json
import random

import numpy as np
import opencc

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_line import load_v98_verses

HAN = re.compile(r"[\u3400-\u9fff]")
T2S = opencc.OpenCC("t2s")
BASE2 = r"D:\Program Files\WorkBuddy\bshtmp\work\lhm_teng_base2.json"
WIN_BACK, WIN_FWD = 40, 120


def build_codes(seqs, sentinel, mp=None):
    if mp is None:
        mp = {}
        nxt = 0
        for s in seqs:
            for ch in s:
                if ch not in mp:
                    mp[ch] = nxt
                    nxt += 1
    MAXL = 7
    B = np.full((len(seqs), MAXL), sentinel, dtype=np.int32)
    L = np.zeros(len(seqs), dtype=np.int32)
    for i, s in enumerate(seqs):
        chs = list(s)[:MAXL]
        L[i] = len(chs)
        for j, c in enumerate(chs):
            B[i, j] = mp.get(c, sentinel)
    return B, L, mp


def sim_best(UB, UL, VB, VL, lo, hi):
    p = np.arange(UB.shape[1])
    okv = (p[None, :] < UL[:, None])[:, None, :, None]
    TB = VB[lo:hi]
    okt = (p[None, :] < VL[lo:hi][:, None])[None, :, None, :]
    eq = (UB[:, None, :, None] == TB[None, :, None, :]) & okv & okt
    cnt = eq.sum(axis=(2, 3)).astype(np.float32)
    np.minimum(cnt, UL[:, None].astype(np.float32), out=cnt)
    S = cnt / np.maximum(UL[:, None].astype(np.float32), 1)
    j = np.argmax(S, axis=1)
    return lo + j, S[np.arange(len(j)), j]


def global_best(UB, UL, VB, VL):
    M = len(UB)
    best = np.zeros(M, dtype=np.int64)
    bsc = np.zeros(M, dtype=np.float32)
    for lo in range(0, len(VB), 60000):
        hi = min(lo + 60000, len(VB))
        j, s = sim_best(UB, UL, VB, VL, lo, hi)
        upd = s > bsc
        best[upd] = j[upd]
        bsc[upd] = s[upd]
    return best, bsc


def local_walk(UB, UL, VB, VL):
    gb, gs = global_best(UB, UL, VB, VL)
    M = len(UB)
    out = np.zeros(M, dtype=np.int64)
    osc = np.zeros(M, dtype=np.float32)
    prev = None
    for i in range(M):
        if prev is None:
            out[i], osc[i] = gb[i], gs[i]
        else:
            lo = max(0, prev - WIN_BACK)
            hi = min(len(VB), prev + WIN_FWD)
            if hi - lo < 8:
                lo, hi = max(0, prev - 8), min(len(VB), max(0, prev - 8) + 16)
            j, s = sim_best(UB[i:i + 1], UL[i:i + 1], VB, VL, lo, hi)
            if s[0] >= 0.45:
                out[i], osc[i] = int(j[0]), float(s[0])
            else:
                out[i], osc[i] = gb[i], gs[i]
        prev = int(out[i])
    return out, osc


def report(name, best, sc):
    ok = sc >= 0.55
    idxs = best[ok]
    d = np.diff(idxs) if len(idxs) > 1 else np.array([])
    local = float(np.mean((d >= 0) & (d <= 4))) if len(d) else 0.0
    print("  %-14s n=%-5d 命中%.3f  局部%.3f  距中位%.1f"
          % (name, len(best), ok.mean(), local, np.median(d) if len(d) else -1))
    return ok.mean(), local


def main():
    vs = load_v98_verses(verbose=True)
    vtexts = [T2S.convert(v[1]) for v in vs]
    VB, VL, mp = build_codes(vtexts, -1)
    print("1998 韵句 %d" % len(vtexts))

    d = json.load(open(BASE2, encoding="utf-8"))
    pages = d["pages"]
    rng = random.Random(7)
    picks = rng.sample(range(len(pages)), 30)

    rowsA, blocksB = [], []
    for pi in picks:
        pg = pages[pi]
        for t, k in zip(pg["u"], pg["k"]):
            if k != "t":
                continue
            h = "".join(HAN.findall(t))
            if h:
                rowsA.append(T2S.convert(h))
        # 该页的 7 字块（保持页序）
        for t, k in zip(pg["u"], pg["k"]):
            if k != "t":
                continue
            h = "".join(HAN.findall(t))
            for j in range(0, len(h), 7):
                seg = h[j:j + 7]
                if len(seg) >= 4:
                    blocksB.append(T2S.convert(seg))

    print("\n--- A. 整行粒度 ---")
    UA, ULA, _ = build_codes(rowsA, -1, mp)
    bA, sA = local_walk(UA, ULA, VB, VL)
    report("整行", bA, sA)

    print("\n--- B. 7字切块粒度 ---")
    UB, ULB, _ = build_codes(blocksB, -1, mp)
    bB, sB = local_walk(UB, ULB, VB, VL)
    report("7字块", bB, sB)

    print("\n--- 规模对比 ---")
    print("  整行数 %d   7字块数 %d   1998韵句 %d" % (len(rowsA), len(blocksB), len(vtexts)))


if __name__ == "__main__":
    main()
