# -*- coding: utf-8 -*-
"""**长行切分可行性实测** —— 誊印本「一行挤两个韵句」的还原方案验证。

问题
----
`build_codes` 用 `list(s)[:7]` 截断：11~22 字的长行（全书 7.24%）
只拿**前 7 字**去比 ⇒ 后面的韵句内容**根本没进比较**。
后果：长行 conf 中位 0.571（短行 0.714~0.833），过 0.60 校记闸的比例
48.0% vs 短行 77.8%；且第 2、3 个韵句的异文**全部丢失**。

要验证
------
长行 = 若干个韵句被 OCR 合并。若按 7 字边界切：
  chunk1 = row[0:7]   ↔ 韵句 v
  chunk2 = row[7:14]  ↔ 韵句 v+1
那么 chunk1 对 v 的 LCS 应该高、chunk2 对 v+1 的 LCS 也应该高。

本脚本对每个长行做**边界搜索**（p ∈ [3..9]），报告：
  * 固定切点 p=7 时的 chunk1/chunk2 得分
  * 最优切点的得分与位置
  * 最优切点相对 p=7 的偏移分布（判断「固定 7 字切」是否够用）

跑法（环境 A）：
  D:/Python/Python314/python.exe diag_lhm_longrow.py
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
from lhm_align_row7 import build_codes, T2S
from lhm_sim2 import sim_block_lcs

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")


def lcs_len(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = max(cur[j - 1], prev[j])
        prev = cur
    return prev[len(b)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base3.json"))
    ap.add_argument("--align", default=os.path.join(OUTDIR, "line_map12.npz"))
    ap.add_argument("--vols", default="165,97,77")
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()

    verses = load_v98_verses(verbose=False)
    vtexts = [T2S.convert(v[1]) for v in verses]
    VB, VL, vmap = build_codes(vtexts, -1)

    d = json.load(open(a.base, encoding="utf-8"))
    rows = load_rows(d["pages"])
    rtexts = [T2S.convert(r[0]) for r in rows]
    z = np.load(a.align)
    r2v = z["row2v"]

    anch = json.load(open(a.anchor if hasattr(a, "anchor") else
                          os.path.join(OUTDIR, "vol_anchor8.json"), encoding="utf-8"))
    targets = set(int(x) for x in a.vols.split(","))

    picks = []
    for k, v in anch.items():
        if "附册" in k or v.get("vol") not in targets:
            continue
        for ri in range(int(v["r0"]), int(v["r1"])):
            if len(rtexts[ri]) > 7 and r2v[ri] >= 0:
                picks.append((v.get("vol"), ri, int(r2v[ri])))
    print("全书长行且已匹配的行：%d 个" % len(picks))
    step = max(1, len(picks) // a.n)
    picks = picks[::step][:a.n]

    off_hist = collections.Counter()
    fix7 = []
    bestp = []
    print("\n%-4s %-24s %-8s %-14s %5s %5s %-14s %5s" %
          ("册", "行文", "映射V", "chunk1→V", "LCS", "p*", "chunk2→V", "LCS"))
    for vol, ri, v in picks:
        row = rtexts[ri]
        # chunk1 = row[0:7]
        c1 = row[:7]
        l1 = lcs_len(c1, vtexts[v]) / max(1, min(len(c1), len(vtexts[v])))
        # 最优切点
        best = (-1, None, None, None)
        for p in range(3, min(len(row) - 2, 10)):
            t = row[p:p + 7]
            if len(t) < 3:
                continue
            for k in range(1, 4):
                vv = v + k
                if vv >= len(vtexts):
                    continue
                l2 = lcs_len(t, vtexts[vv]) / max(1, min(len(t), len(vtexts[vv])))
                if l2 > best[0]:
                    best = (l2, p, vv, t)
        l2, p, vv, t = best
        off_hist[p - 7] += 1
        fix7.append(l1)
        bestp.append(l2)
        print("%-4s %-24s V%-7d %-14s %5.2f %5s %-14s %5.2f" %
              (vol, row[:24], v, vtexts[v][:14], l1, p, vtexts[vv][:14] if vv else "-", l2))
        if vv:
            print("      chunk1=%s   chunk2(p=%d)=%s   目标=%s / %s"
                  % (c1, p, t, vtexts[v][:12], vtexts[vv][:12]))

    print("\n最优切点相对 p=7 的偏移分布：%s" % dict(sorted(off_hist.items())))
    print("chunk1 对首韵句的 LCS 中位：%.3f" % float(np.median(fix7)))
    print("最优 chunk2 对次韵句的 LCS 中位：%.3f" % float(np.median(bestp)))
    print("chunk2 得分 ≥0.6 的比例：%.1f%%"
          % (100.0 * float(np.mean([x >= 0.6 for x in bestp]))))


if __name__ == "__main__":
    main()
