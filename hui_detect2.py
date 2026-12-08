# -*- coding: utf-8 -*-
"""回目识别 v2：
  判据A（几何·版心带）: 书眉固定出现在页首 2 个 / 页尾 2 个 unit
  判据B（语义·回目联句）: 真回目标题后紧跟 7 字联句
  判据C（全局·严格递增）: 真回目依次为 1,2,...,40
"""
import os, sys, re, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from hui_global import RE_HUI

base = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\book_base.json", encoding="utf-8"))
pages = [(p["p"], p["u"]) for p in base["pages"]]

SHUMEI_PAT = re.compile(r"(筆生花|生花|繡像|繡像筆|像筆|捲|卷|第[0-9]+[卷捲]|[0-9]+)")


def in_shumei_zone(idx, n, band=2):
    return idx < band or idx >= n - band


def hanlen(s):
    return len([c for c in s if c.strip() and c not in "，。！？、；：　 \t"])


cands = []
for pno, units in pages:
    if pno < 12:
        continue
    n = len(units)
    for i, u in enumerate(units):
        t = u.strip()
        m = RE_HUI.match(t)
        if not m:
            continue
        nxt = units[i + 1].strip() if i + 1 < n else ""
        prev = units[i - 1].strip() if i > 0 else ""
        zone = in_shumei_zone(i, n)
        cands.append({
            "page": pno, "idx": i, "n": n, "text": t, "digits": m.group(1),
            "nxt": nxt, "nxt_len": hanlen(nxt), "prev": prev,
            "zone": zone, "rel": (i / (n - 1)) if n > 1 else 0.0,
        })

print("全部「第X回」: %d" % len(cands))
zc = collections.Counter("版心带内" if c["zone"] else "版心带外" for c in cands)
print("  ", dict(zc))
print()
print("版心带外的候选：")
for c in cands:
    if not c["zone"]:
        tag = "★联句" if 6 <= c["nxt_len"] <= 8 else ("联?" if 4 <= c["nxt_len"] <= 12 else "")
        print("p%-5d [%3d/%3d] %-14s -> %-26s nxt=%2d %s"
              % (c["page"], c["idx"], c["n"], c["text"], c["nxt"][:24], c["nxt_len"], tag))

# 版心带内样本
print()
print("版心带内样本（前后各1条看上下文）:")
shown = 0
for c in cands:
    if c["zone"] and shown < 14:
        print("p%-5d [%3d/%3d] %-12s | prev=%-16s nxt=%s"
              % (c["page"], c["idx"], c["n"], c["text"], c["prev"][:14], c["nxt"][:22]))
        shown += 1

json.dump(cands, open(r"D:\Program Files\WorkBuddy\bshtmp\work\hui_cands.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
