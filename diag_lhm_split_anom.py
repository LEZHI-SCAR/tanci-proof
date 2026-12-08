# -*- coding: utf-8 -*-
"""**切分异常排查** —— 定位韵句间隔异常大的切分。

切分器在 3,000 个长行上出现 1 例「相邻段韵句间隔 = 17」，
意味着第 2 段跳过了 16 个韵句 —— 要么是真跳过（罕见），
要么是**切分错位**（把 A 的文字记到 B 的账上）。

判据：间隔越大 ⇒ 越可疑。
  * 间隔 1：连续，正常。
  * 间隔 2：跳一格，常见（长行中间少一个韵句）。
  * 间隔 ≥3：**必须逐条看**，看该段文字是否真的更像那个韵句。

跑法（环境 A）：
  D:/Python/Python314/python.exe diag_lhm_split_anom.py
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
    ap.add_argument("--split", default=os.path.join(OUTDIR, "split_map_test.npz"))
    ap.add_argument("--align", default=os.path.join(OUTDIR, "line_map12mr.npz"))
    ap.add_argument("--maxgap", type=int, default=3)
    ap.add_argument("--dump", type=int, default=40)
    a = ap.parse_args()

    verses = load_v98_verses(verbose=False)
    vtexts = [T2S.convert(v[1]) for v in verses]

    d = json.load(open(a.base, encoding="utf-8"))
    rows = load_rows(d["pages"])
    rtexts = [T2S.convert(r[0]) for r in rows]

    z = np.load(a.align)
    row2v = z["row2v"]
    v2row = z["v2row"]

    s = np.load(a.split)
    spl_ri = s["spl_ri"]
    spl_off = s["spl_off"]
    spl_v = s["spl_v"]
    spl_lcs = s["spl_lcs"]
    spl_conf = s["spl_conf"]

    # 按行分组
    by_row = collections.defaultdict(list)
    for k in range(len(spl_ri)):
        by_row[int(spl_ri[k])].append(k)

    gaps = collections.Counter()
    anomalies = []
    for ri, ks in by_row.items():
        ks.sort(key=lambda k: spl_off[k][0])
        for j in range(1, len(ks)):
            g = int(spl_v[ks[j]]) - int(spl_v[ks[j - 1]])
            gaps[g] += 1
            if g >= a.maxgap:
                anomalies.append((ri, ks, g))

    print("===== 韵句间隔分布 =====")
    for g in sorted(gaps):
        print("  间隔 %-3d : %d" % (g, gaps[g]))
    print("\n异常（间隔 ≥ %d）：%d 例" % (a.maxgap, len(anomalies)))

    for ri, ks, g in anomalies[:a.dump]:
        print("\n--- 行%-7d (len=%d)  → V%d，间隔 %d ---"
              % (ri, len(rtexts[ri]), int(row2v[ri]), g))
        print("  整行：%s" % rtexts[ri][:50])
        for k in ks:
            i0, i1 = int(spl_off[k][0]), int(spl_off[k][1])
            vv = int(spl_v[k])
            seg = rtexts[ri][i0:i1]
            # 与「跳过的中间韵句」比一比，看是否错位
            mid_best = (0.0, -1)
            for m in range(int(spl_v[ks[0]]) + 1, vv):
                sc = lcs_bits(seg, vtexts[m]) / max(1.0, min(len(seg), len(vtexts[m])))
                if sc > mid_best[0]:
                    mid_best = (sc, m)
            print("   段[%2d:%2d] → V%-7d LCS=%d conf=%.2f  「%s」 vs 「%s」"
                  % (i0, i1, vv, int(spl_lcs[k]), float(spl_conf[k]), seg, vtexts[vv]))
            print("        跳过的中间韵句里最像的：V%d conf=%.2f「%s」"
                  % (mid_best[1], mid_best[0], vtexts[mid_best[1]]))


if __name__ == "__main__":
    main()
