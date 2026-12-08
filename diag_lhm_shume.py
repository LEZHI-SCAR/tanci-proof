# -*- coding: utf-8 -*-
"""统计「书眉/鱼尾」行与短行在全书中的分布。

册首 pos0 大量出现 3 字的「榴花萝 / 相花夢 / 柏花夢」——
这是每页顶端的**书眉（鱼尾）**，不是卷标。
若它遍布全书，则每一页顶部都有 1~2 行噪声，必须在对齐前排除。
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
print("正文行 %d，页 %d" % (len(rows), len(pages)))

lenc = collections.Counter(len(h) for h, _, _ in rows)
print("行长分布:", dict(sorted(lenc.items())))

# 书眉候选：3 字且含「花」
shume = [(i, h) for i, (h, pi, li) in enumerate(rows)
         if len(h) == 3 and h[1] == "花"]
print("\n3字含「花」的行: %d 行" % len(shume))
c = collections.Counter(h for _, h in shume)
print("  行型 %d 种，前 25:" % len(c))
for t, n in c.most_common(25):
    print("    %-6s x%d" % (t, n))

# 每页最多几个书眉行？
perpage = collections.Counter()
pg = collections.defaultdict(int)
for i, (h, pi, li) in enumerate(rows):
    if len(h) == 3 and h[1] == "花":
        pg[pi] += 1
print("\n每页书眉行数分布:", dict(sorted(collections.Counter(pg.values()).items())))

# 这些行在页内的位置（li）分布
lipos = collections.Counter()
for i, (h, pi, li) in enumerate(rows):
    if len(h) == 3 and h[1] == "花":
        lipos[li] += 1
print("页内行号位置 top20:", lipos.most_common(20))

# 若排除书眉后，长度=3 的还剩多少
short3 = [(i, h) for i, (h, pi, li) in enumerate(rows) if len(h) == 3]
print("\n全部 3 字行: %d 行，其中含「花」%d 行" % (len(short3), len(shume)))
c3 = collections.Counter(h for _, h in short3 if h[1] != "花")
print("不含花的 3 字行行型 top30:")
for t, n in c3.most_common(30):
    print("    %-6s x%d" % (t, n))
