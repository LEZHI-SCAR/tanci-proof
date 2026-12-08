# -*- coding: utf-8 -*-
"""页面级回号观测统计。

版心结构（实测）：
  [0] 書名（如「趙模筆生花」「捷業筆生花匯發一」）
  [1] 卷次（如「捲二」「捲一」）
  [2] 回号（如「第十四回」）     <- 版心含回号！
  页尾同理，倒序排列。

因此**每一页都带有该页所属回目的回号**，这是全书回号的最密观测源。
"""
import os, sys, re, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from hui_global import RE_HUI

base = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\book_base.json", encoding="utf-8"))
pages = [(p["p"], p["u"]) for p in base["pages"]]

obs = {}   # page -> list of (idx, zone, text, digits)
for pno, units in pages:
    if pno < 12:
        continue
    n = len(units)
    lst = []
    for i, u in enumerate(units):
        s = u.strip()
        m = RE_HUI.match(s)
        if not m:
            continue
        zone = "head" if i < 2 else ("tail" if i >= n - 2 else "mid")
        lst.append((i, zone, s, m.group(1)))
    obs[pno] = lst

print("有观测的页: %d / %d" % (sum(1 for v in obs.values() if v), len(obs)))

# 分布
zc = collections.Counter()
for v in obs.values():
    for i, zone, s, d in v:
        zc[zone] += 1
print("按区带:", dict(zc))

# 每页观测数
cn = collections.Counter(len(v) for v in obs.values())
print("每页观测数分布:", dict(sorted(cn.items())))

print()
print("=" * 78)
print("页级观测（仅显示 mid 区带的页，因为它们是正文回目行）")
print("=" * 78)
midpages = [(p, v) for p, v in sorted(obs.items()) if any(z == "mid" for _, z, _, _ in v)]
print("含 mid 观测的页: %d" % len(midpages))
for p, v in midpages:
    for i, zone, s, d in v:
        if zone == "mid":
            print("  p%-5d [%s] %s" % (p, s[:16], ""))
            break

print()
print("=" * 78)
print("head/tail 区带观测（版心回号）抽样 p12-p60")
print("=" * 78)
for p, v in sorted(obs.items()):
    if p > 60:
        break
    for i, zone, s, d in v:
        print("  p%-5d %-5s %-16s" % (p, zone, s[:14]))

json.dump({str(k): v for k, v in obs.items()},
          open(r"D:\Program Files\WorkBuddy\bshtmp\work\hui_obs.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
