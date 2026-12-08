# -*- coding: utf-8 -*-
"""架构决策测量：正序数据上，**字符级 DP 对齐**的命中上限是多少？

背景
----
旧数据（竖栏倒序）下字符级 DP 命中上限只有 0.318，被判为「不可行」，
行级对齐 v3/v4 因此成为主线。现在正序重排已修复倒序，
**必须重测**：若字符级 DP 可行，它天然处理「一列含 2~3 韵句」的合并问题，
架构可以大幅简化。

做法
----
  1. 用局部走查（audit_reorder2 已验证可靠）在 1998 侧定位某页的对应区间；
  2. 取誊印侧该页字符流 T 与 1998 侧该区间字符流 V；
  3. 做字符级 Needleman-Wunsch（固定 gap），统计：
       命中率 = 对齐上的字符里「两字相同」的比例
       缺字率 = V 有多少字符没被 T 覆盖（OCR 缺字）
       讹字率 = 对齐上但两字不同的比例
  4. 若命中率高，字符级 DP 可行；若低，行级对齐仍是唯一出路。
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


def local_walk(UB, UL, VB, VL, back=40, fwd=120):
    gb, gs = global_best(UB, UL, VB, VL)
    M = len(UB)
    out = np.zeros(M, dtype=np.int64)
    osc = np.zeros(M, dtype=np.float32)
    prev = None
    for i in range(M):
        if prev is None:
            out[i], osc[i] = gb[i], gs[i]
        else:
            lo = max(0, prev - back)
            hi = min(len(VB), prev + fwd)
            if hi - lo < 8:
                lo, hi = max(0, prev - 8), min(len(VB), max(0, prev - 8) + 16)
            j, s = sim_best(UB[i:i + 1], UL[i:i + 1], VB, VL, lo, hi)
            if s[0] >= 0.45:
                out[i], osc[i] = int(j[0]), float(s[0])
            else:
                out[i], osc[i] = gb[i], gs[i]
        prev = int(out[i])
    return out, osc


def nw_char(V, T, gap=-1.0, match=1.0, mismatch=-0.6):
    """字符级 Needleman-Wunsch（最大化）。**参考实现**（纯 Python 双循环）。

    F[i, j]：V 的前 i 个字符与 T 的前 j 个字符的最优得分。
      对角 F[i-1,j-1] + s(V[i-1], T[j-1])   配对
      上   F[i-1,j]   + gap                V 多出（OCR 缺字）
      左   F[i,j-1]   + gap                T 多出（讹字/多字）
    返回 (same, wrong, missing)。
    """
    V = list(V)
    T = list(T)
    n, m = len(V), len(T)
    NEG = -1e18
    F = [[NEG] * (m + 1) for _ in range(n + 1)]
    F[0][0] = 0.0
    for i in range(1, n + 1):
        F[i][0] = i * gap
    for j in range(1, m + 1):
        F[0][j] = j * gap
    for i in range(1, n + 1):
        vi = V[i - 1]
        Fi, Fp = F[i], F[i - 1]
        for j in range(1, m + 1):
            d = Fp[j - 1] + (match if vi == T[j - 1] else mismatch)
            u = Fp[j] + gap
            l = Fi[j - 1] + gap
            Fi[j] = d if d >= u and d >= l else (u if u >= l else l)
    # 回填
    i, j = n, m
    same = wrong = missing = 0
    while i > 0 and j > 0:
        d = F[i - 1][j - 1] + (match if V[i - 1] == T[j - 1] else mismatch)
        u = F[i - 1][j] + gap
        l = F[i][j - 1] + gap
        cur = F[i][j]
        if abs(cur - d) < 1e-2:
            if V[i - 1] == T[j - 1]:
                same += 1
            else:
                wrong += 1
            i -= 1
            j -= 1
        elif abs(cur - u) < 1e-2:
            missing += 1
            i -= 1
        else:
            j -= 1
    missing += i
    return same, wrong, missing


def main():
    vs = load_v98_verses(verbose=True)
    vtexts = [T2S.convert(v[1]) for v in vs]
    VB, VL, mp = build_codes(vtexts, -1)
    # 字符级 1998 流（保留卷界，便于定位）
    vstream = []
    vidx = []
    for i, t in enumerate(vtexts):
        for c in t:
            vstream.append(c)
            vidx.append(i)
    vstream = np.array(vstream)
    vidx = np.array(vidx)

    d = json.load(open(BASE2, encoding="utf-8"))
    pages = d["pages"]
    # 按册分组，取每册中位页（与 audit_reorder2 一致，那里的定位已被验证可靠）
    byf = {}
    for pi, pg in enumerate(pages):
        byf.setdefault(pg["f"], []).append(pi)
    picks = []
    for f, idxs in byf.items():
        if "附册" in f:
            continue
        picks.append(idxs[len(idxs) // 2])
    rng = random.Random(11)
    rng.shuffle(picks)
    picks = picks[:14]

    print("%-4s %-6s %-7s %-7s %-7s %-7s %s" % ("页", "字数", "命中率", "讹字", "缺字", "区间跨度", "区间"))
    agg = []
    for pi in picks:
        pg = pages[pi]
        tstream = []
        for t, k in zip(pg["u"], pg["k"]):
            if k != "t":
                continue
            h = "".join(HAN.findall(t))
            tstream.extend(T2S.convert(h))
        if len(tstream) < 40:
            continue
        T = np.array(tstream)
        # 局部走查定位：该页 7 字块 -> 1998 韵句下标
        blocks = []
        for t, k in zip(pg["u"], pg["k"]):
            if k != "t":
                continue
            h = "".join(HAN.findall(t))
            for j in range(0, len(h), 7):
                seg = h[j:j + 7]
                if len(seg) >= 4:
                    blocks.append(T2S.convert(seg))
        UB, ULB, _ = build_codes(blocks, -1, mp)
        best, sc = local_walk(UB, ULB, VB, VL)
        ok = sc >= 0.55
        if ok.sum() < 3:
            continue
        # 取「最长连续段」而不是 min/max —— 首块的 global_best 可能是噪声
        idxs = best[ok]
        seg = []
        cur = []
        for x in idxs:
            if cur and x > cur[-1] and x - cur[-1] <= 4:
                cur.append(int(x))
            else:
                if len(cur) > len(seg):
                    seg = cur
                cur = [int(x)]
        if len(cur) > len(seg):
            seg = cur
        if len(seg) < 6:
            print("%-4d %-6d  -- 连续段仅 %d，跳过" % (pi, len(T), len(seg)))
            continue
        v0, v1 = seg[0], seg[-1]
        # 字符区间
        c0 = int(vidx[v0])
        c1 = int(vidx[min(v1, len(vidx) - 1)]) + 7
        Vs = vstream[c0:c1]
        # 截到相近长度
        if len(T) < len(Vs):
            Vs = Vs[:len(T)]
        else:
            T = T[:len(Vs)]
        if len(Vs) < 30:
            continue
        same, wrong, missing = nw_char(list(np.asarray(Vs).ravel()), list(np.asarray(T).ravel()))
        aligned = same + wrong
        hit = same / max(len(Vs), 1)
        werr = wrong / max(aligned, 1)
        merr = missing / max(len(Vs), 1)
        agg.append((hit, werr, merr))
        print("%-4d %-6d %.3f   %.3f   %.3f   %-7d V%d-V%d"
              % (pi, len(T), hit, werr, merr, v1 - v0, v0, v1))

    if agg:
        a = np.array(agg)
        print("\n平均: 命中率 %.3f  讹字率 %.3f  缺字率 %.3f" % (a[:, 0].mean(), a[:, 1].mean(), a[:, 2].mean()))


if __name__ == "__main__":
    main()
