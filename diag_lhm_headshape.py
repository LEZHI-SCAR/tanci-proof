# -*- coding: utf-8 -*-
"""统计每册前 6 行的形态分布，用于设计「结构标记行」探测器。

目标：把「册首标记行」（第X册 / 第X卷 / 纯卷号 / 书名）从对齐中排除，
它们在 1998 侧无对应（1998 只有「第X卷」卷标，且编号体系不同）。
"""
import os
import re
import sys
import json
import collections

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_dp import load_rows

BASE = r"D:\Program Files\WorkBuddy\bshtmp"

d = json.load(open(os.path.join(BASE, "work", "lhm_teng_base3.json"), encoding="utf-8"))
pages = d["pages"]
rows = load_rows(pages)

byf = collections.OrderedDict()
for i, (h, pi, li) in enumerate(rows):
    byf.setdefault(pages[pi]["f"], []).append((i, h.strip()))

cnt = collections.Counter()
for f, lst in byf.items():
    for k, (i, t) in enumerate(lst[:6]):
        cnt[(k, len(t), t)] += 1

# 按长度分组的形态摘要
bylen = collections.defaultdict(collections.Counter)
for (k, L, t), n in cnt.items():
    bylen[k][L] += n
print("前 6 行的长度分布（位置 -> 长度 -> 次数）:")
for k in range(6):
    print("  位置%d: %s" % (k, sorted(bylen[k].items())))

print("\n位置 0~2 的全部行型（长度<=8）:")
for (k, L, t), n in sorted(cnt.items()):
    if k <= 2 and L <= 8:
        print("   pos%d len%d %-14s x%d" % (k, L, t, n))
