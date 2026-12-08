# -*- coding: utf-8 -*-
"""诊断：长行的对齐状态分布。
切分器目前只对「已被 DP 认领」的长行做切分（首段韵句必须 == 原对齐认领韵句）。
未认领的长行（row2v < 0）无法切分 ⇒ 它的相邻韵句异文仍全部丢失。
量化这个缺口有多大。
"""
import json
import re
import sys
import collections

import numpy as np

sys.path.insert(0, ".")
from lhm_align_dp import load_rows
import opencc

_d = json.load(open("work/lhm_teng_base3.json", encoding="utf-8"))
rows = load_rows(_d["pages"])
_t2s = opencc.OpenCC("t2s")
HAN = re.compile(r"[\u4e00-\u9fff]")
rhan = ["".join(HAN.findall(_t2s.convert(r[0]))) for r in rows]

lm = np.load("work/lhm_align_page/line_map12mr.npz", allow_pickle=True)
row2v = lm["row2v"]

sp = np.load("work/lhm_align_page/split_map.npz", allow_pickle=True)
s_ri = np.unique(sp["spl_ri"])

lens = np.array([len(h) for h in rhan])
long_mask = lens > 7
n_long = int(long_mask.sum())
aligned_long = int(((row2v >= 0) & long_mask).sum())
unaligned_long = int(((row2v < 0) & long_mask).sum())
print("长行（>7 字）总数：%d" % n_long)
print("  已认领：%d（%.1f%%）" % (aligned_long, 100.0 * aligned_long / max(1, n_long)))
print("  未认领：%d（%.1f%%）" % (unaligned_long, 100.0 * unaligned_long / max(1, n_long)))

# 切分器覆盖了多少长行
in_split = np.zeros(len(rhan), dtype=bool)
in_split[s_ri] = True
print("  已被切分器覆盖：%d" % int((in_split & long_mask).sum()))
print("  已认领但未切分：%d" % int((aligned_long & ~in_split).sum()))

# 未认领长行的长度分布与潜在新增韵句数
ul = lens[(row2v < 0) & long_mask]
print("\n未认领长行长度分布：%s" % dict(sorted(collections.Counter(ul.tolist()).items())))
print("  平均长 %.1f 字 ⇒ 若能切分，理论可新增韵句 ≈ %d 条"
      % (ul.mean() if len(ul) else 0, int(sum((ul - 1) // 7))))

# 这些未认领长行落在哪些韵句区间？找前后已认领的韵句，看有多少「空洞」
v2row = lm["v2row"]
gaps = 0
for ri in np.where((row2v < 0) & long_mask)[0][:2000]:
    lo, hi = ri - 40, ri + 40
    lo, hi = max(0, lo), min(len(row2v), hi)
    nb = [int(row2v[j]) for j in range(lo, hi)
          if row2v[j] >= 0 and int(row2v[j]) != int(row2v[ri])]
    if len(nb) >= 2:
        a, b = min(nb), max(nb)
        if b - a > 1:
            gaps += 1
print("\n抽样 2000 条未认领长行：前后邻韵句有空洞的 %d 条（%.1f%%）"
      % (gaps, 100.0 * gaps / 2000))
