# -*- coding: utf-8 -*-
"""诊断誊印底稿里的「第X册/卷/回」结构性标记行长什么样。

只看正文行（k=='t'、汉字>=3、跳过附册），统计以「第」开头且总长很短的行。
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
print("正文行数 %d" % len(rows))

c = collections.Counter()
samples = collections.defaultdict(list)
for h, pi, li in rows:
    t = h.strip()
    if t.startswith("第") and len(t) <= 8:
        c[t] += 1
        if len(samples[t]) < 3:
            samples[t].append((pages[pi]["f"], t))

print("以「第」开头且 len<=8 的行型：%d 种，合计 %d 行" % (len(c), sum(c.values())))
for t, n in c.most_common(60):
    print("  %-10s x%-4d %s" % (t, n, samples[t][0]))
