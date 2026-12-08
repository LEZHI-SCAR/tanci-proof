# -*- coding: utf-8 -*-
"""回目候选全量诊断：列出全书所有「第X回」出现（含被过滤的），以及目录页内容。"""
import os, sys, re, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import huifix
from hui_global import RE_HUI

base = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\book_base.json", encoding="utf-8"))
pages = [(p["p"], p["u"]) for p in base["pages"]]

print("=" * 70)
print("A. 全书所有「第X回」原始出现（不做任何过滤）")
print("=" * 70)
raw = []
for pno, units in pages:
    for i, u in enumerate(units):
        t = u.strip()
        m = RE_HUI.match(t)
        if m:
            raw.append((pno, i, len(units), t, m.group(1)))
print("总出现次数:", len(raw))
cnt = collections.Counter(r[3] for r in raw)
for k, v in sorted(cnt.items(), key=lambda x: -x[1]):
    print("   %-14s x%d" % (k, v))

print()
print("=" * 70)
print("B. 目录页内容")
print("=" * 70)
for pno, units in pages:
    if pno < 12:
        print("--- p%d (%d units) ---" % (pno, len(units)))
        for i, u in enumerate(units):
            print("   [%2d] %s" % (i, u.strip()[:70]))
