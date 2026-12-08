# -*- coding: utf-8 -*-
"""回目观测 v2：版心带 = 页首3 / 页尾3。

版心结构实测：
  head: [0]書名 [1]卷次 [2]回号   (p517: 趙模筆生花 / 捲二 / 第十四回)
  tail: [...][n-3]回号 [n-2]卷次 [n-1]書名

因此版心里的「第X回」= 该页所属回目的回号，是全书最密的回号观测。
但版心 OCR 噪声大（捲一→第一回 等），需与正文回目行交叉。
"""
import os, sys, re, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from hui_global import RE_HUI

base = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\book_base.json", encoding="utf-8"))
pages = [(p["p"], p["u"]) for p in base["pages"]]

obs = {}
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
        zone = "head" if i < 3 else ("tail" if i >= n - 3 else "mid")
        lst.append({"idx": i, "zone": zone, "text": s, "digits": m.group(1),
                    "nxt": units[i + 1].strip() if i + 1 < n else ""})
    obs[pno] = lst

zc = collections.Counter(z for v in obs.values() for x in v for z in [x["zone"]])
print("区带观测统计:", dict(zc))
print("有观测页: %d / %d" % (sum(1 for v in obs.values() if v), len(obs)))
cn = collections.Counter(len(v) for v in obs.values())
print("每页观测数:", dict(sorted(cn.items())))

mid = [(p, x) for p, v in sorted(obs.items()) for x in v if x["zone"] == "mid"]
print("\nmid（正文区，回目行）共 %d 处" % len(mid))
print("%-6s %-5s %-16s %-6s %s" % ("page", "idx", "text", "nlen", "next"))
for p, x in mid:
    nl = len([c for c in x["nxt"] if c.strip()])
    print("p%-5d %-5d %-16s %-6d %s" % (p, x["idx"], x["text"][:14], nl, x["nxt"][:20]))

json.dump({str(k): v for k, v in obs.items()},
          open(r"D:\Program Files\WorkBuddy\bshtmp\work\hui_obs.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
