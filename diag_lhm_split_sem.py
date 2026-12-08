# -*- coding: utf-8 -*-
"""**长行切分的语义验证** —— 切出的段到底对应哪些韵句。

要回答的三个问题
----------------
① **切出的段是否真的对应「连续的下一个韵句」**？
   DP 假设「长行第 j 段 → 韵句 v0+j」。但若长行中间**跳过了**一个韵句
   （如样例 行50166：V59416 → V59418，中间 V59417 被跳过），
   那么 v0+j 这个假设就**错位一格**，会把 A 的文字记到 B 的账上。

② **切分会不会抢走别的行已认领的韵句**？
   上一轮测得「v+1 无人认领」占 99.7%，但那是针对**第一尾段**。
   第二尾段（v+2）呢？必须逐段查。

③ **切出的韵句是否与「下一行认领的韵句」构成区间覆盖**？
   长行 ri 认领 v0，下一行 ri' 认领 vnx。
   若切分正确，应有 v0 < v1 < ... < vk < vnx，
   即长行「吞掉」的韵句恰好是 (v0, vnx) 区间。

跑法（环境 A）：
  D:/Python/Python314/python.exe diag_lhm_split_sem.py
"""
import os
import sys
import json
import argparse
import collections

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_dp import load_rows
from lhm_align_line import load_v98_verses
from lhm_align_row7 import T2S

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")


def lcs_bits(a, b):
    m = len(b)
    if m == 0 or not a:
        return 0
    PM = {}
    for i, ch in enumerate(b):
        PM[ch] = PM.get(ch, 0) | (1 << i)
    mask = (1 << m) - 1
    V = mask
    for ch in a:
        U = V & PM.get(ch, 0)
        V = ((V + U) | (V - U)) & mask
    return m - bin(V).count("1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base3.json"))
    ap.add_argument("--align", default=os.path.join(OUTDIR, "line_map12mr.npz"))
    ap.add_argument("--limit", type=int, default=4000)
    ap.add_argument("--dump", type=int, default=15)
    a = ap.parse_args()

    verses = load_v98_verses(verbose=False)
    vtexts = [T2S.convert(v[1]) for v in verses]
    n_v = len(vtexts)

    d = json.load(open(a.base, encoding="utf-8"))
    rows = load_rows(d["pages"])
    rtexts = [T2S.convert(r[0]) for r in rows]
    M = len(rtexts)

    z = np.load(a.align)
    row2v = z["row2v"]
    v2row = z["v2row"]

    nxt_v = np.full(M, -1, dtype=np.int64)
    last = -1
    for ri in range(M - 1, -1, -1):
        nxt_v[ri] = last
        v = int(row2v[ri])
        if v >= 0:
            last = v

    long_rows = [ri for ri in range(M) if len(rtexts[ri]) > 7 and row2v[ri] >= 0]
    long_rows = long_rows[:a.limit]

    # 逐段独立搜索最优切点（不预设「第 j 段 = 韵句 v0+j」）
    # 对每段，在 (v0, vnx) 区间内自由选韵句，只要求严格递增。
    seg_owner = collections.Counter()   # 切出的韵句 → 是否已被别的行认领
    taken = 0
    free = 0
    interval_ok = 0
    interval_bad = 0
    gap_used = collections.Counter()    # 相邻段韵句间隔
    dups = []
    covered = 0
    total_v = 0

    for ri in long_rows:
        row = rtexts[ri]
        v0 = int(row2v[ri])
        vnx = int(nxt_v[ri])
        hi = vnx - 1 if vnx > v0 else min(n_v - 1, v0 + 3)
        if hi <= v0:
            continue
        L = len(row)
        # 段数：行内能装下几段（每段 ≥5 字）
        max_seg = min(3, L // 6)
        if max_seg < 1:
            continue

        # DP：dp[(i, j)] = 覆盖行前 i 字、用了 j 段时的最大总分
        # 转移时目标韵句自由选择 ∈ (v0, hi]，但必须严格递增
        dpt = {}
        for sl in range(3, min(L, 12) + 1):
            sc = lcs_bits(row[:sl], vtexts[v0])
            dpt[(sl, 0)] = (sc, [(0, sl, v0)])
        for j in range(1, max_seg + 1):
            for i in range(1, L + 1):
                for sl in range(3, min(L - i, 12) + 1):
                    prev = dpt.get((i, j - 1))
                    if prev is None:
                        continue
                    lastv = prev[1][-1][2]
                    seg = row[i:i + sl]
                    for vv in range(lastv + 1, hi + 1):
                        if vv >= n_v:
                            break
                        sc = lcs_bits(seg, vtexts[vv])
                        if sc < 3:
                            continue
                        tot = prev[0] + sc
                        key = (i + sl, j)
                        if key not in dpt or tot > dpt[key][0]:
                            dpt[key] = (tot, prev[1] + [(i, i + sl, vv)])
        cands = [(sc, path) for (i, j), (sc, path) in dpt.items() if j >= 1 and i == L]
        if not cands:
            continue
        mx = max(sc for sc, _ in cands)
        sc, path = [x for x in cands if x[0] == mx][0]
        covered += 1

        # ---- ③ 区间覆盖检查 ----
        vs = [p[2] for p in path]
        if vs == sorted(set(vs)) and len(vs) == len(set(vs)):
            if vnx > 0 and vs[-1] < vnx and vs[0] == v0:
                interval_ok += 1
            else:
                interval_bad += 1
        # 相邻间隔
        for k in range(1, len(vs)):
            gap_used[vs[k] - vs[k - 1]] += 1

        # ---- ② 占用检查 ----
        for (i0, i1, vv) in path[1:]:   # 第 1 段是行自己已认领的 v0
            total_v += 1
            if v2row[vv] >= 0:
                taken += 1
                if len(dups) < a.dump:
                    dups.append((ri, vv, int(v2row[vv])))
            else:
                free += 1

    print("===== 语义验证（%d 个长行）=====" % len(long_rows))
    print("可切分：%d（%.1f%%）" % (covered, 100.0 * covered / max(1, len(long_rows))))
    print("③ 区间覆盖正确（vs[0]==v0 且 vs[-1]<v_next）：%d" % interval_ok)
    print("   不符合：%d" % interval_bad)
    print("② 切出的韵句共 %d 条：已被他行认领 %d（%.1f%%）／无人认领 %d"
          % (total_v, taken, 100.0 * taken / max(1, total_v), free))
    print("\n相邻段韵句间隔分布（1 = 连续）：%s" % dict(sorted(gap_used.items())))
    if dups:
        print("\n冲突样例（切出的韵句已被别的行认领）：")
        for ri, vv, owner in dups[:a.dump]:
            print("   行%-7d 切出 V%-7d，但该韵句已被行%d 认领" % (ri, vv, owner))
            print("      切出段文 : %s" % rtexts[ri][:30])
            print("      该韵句文 : %s" % vtexts[vv])
            print("      原主人行 : %s" % rtexts[owner][:20])


if __name__ == "__main__":
    main()
