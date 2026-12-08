# -*- coding: utf-8 -*-
"""回目候选几何诊断：打印每处「第X回」出现的页号、栏内位置比例、前后文。"""
import os, sys, re, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from hui_global import RE_HUI

base = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\book_base.json", encoding="utf-8"))
pages = [(p["p"], p["u"]) for p in base["pages"]]

rows = []
for pno, units in pages:
    n = len(units)
    for i, u in enumerate(units):
        t = u.strip()
        m = RE_HUI.match(t)
        if not m:
            continue
        rel = (i / (n - 1)) if n > 1 else 0.0
        nxt = units[i + 1].strip() if i + 1 < n else ""
        nxt_han = len([c for c in nxt if c not in "，。！？、；：　 \t"])
        prev = units[i - 1].strip() if i > 0 else ""
        rows.append((pno, i, n, rel, t, m.group(1), nxt_han, prev, nxt))

print("共 %d 处" % len(rows))
print("按页号顺序：")
print("%-6s %-4s %-6s %-10s %-6s %-4s %s" % ("page", "idx", "n", "rel", "text", "nxtH", "next"))
for r in rows:
    print("p%-5d %-4d %-6d %-10.3f %-6s %-4d %s" % (r[0], r[1], r[2], r[3], r[4][:10], r[6], r[8][:34]))

print()
print("=" * 70)
print("rel 分布（位置直方图）")
print("=" * 70)
b = collections.Counter()
for r in rows:
    b[int(r[3] * 10)] += 1
for k in sorted(b):
    print("  rel %.1f-%.1f : %d %s" % (k / 10, k / 10 + .1, b[k], "#" * b[k]))
