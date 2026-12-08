# -*- coding: utf-8 -*-
"""用「版心回号变化点」定位漏检回目。

原理
----
版心每页印该页所属回号。若 p_k 版心=十四、p_{k+1} 版心=十六，
则第 15 回的起始页必在 (p_k, p_{k+1}] 之间。

这是最直接的边界定位法，不依赖任何联句猜测。

已知版心观测（页 -> 回号值）按页序列出，找「值上升」的位置。
"""
import os, sys, re, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from hui_global import RE_HUI
import huifix

base = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\book_base.json", encoding="utf-8"))
pages = [(p["p"], p["u"]) for p in base["pages"]]

PUNCT = "，。！？、；：　 \t"
def hl(s):
    return len([c for c in s if c.strip() and c not in PUNCT])
def cn2int(d):
    try:
        return huifix.cn_to_int(d)
    except Exception:
        return None

# 收集版心观测
bx = []
for pno, units in pages:
    if pno < 12:
        continue
    n = len(units)
    for i, u in enumerate(units):
        s = u.strip()
        m = RE_HUI.match(s)
        if m and (i < 3 or i >= n - 3):
            bx.append({"page": pno, "zone": "head" if i < 3 else "tail",
                       "raw": m.group(1), "v": cn2int(m.group(1)),
                       "idx": i, "n": n})
bx.sort(key=lambda r: r["page"])

# 已定锚点
anchors = {12: 1, 49: 2, 84: 3, 126: 4, 159: 5, 196: 6, 234: 7,
           284: 8, 328: 9, 364: 10, 402: 11, 444: 12, 484: 13,
           517: 14, 598: 16, 643: 17, 685: 18, 723: 19, 759: 20,
           799: 21, 834: 22, 877: 23, 915: 24, 962: 25, 999: 26,
           1037: 27, 1126: 29, 1267: 33}

print("版心观测按页序：")
prev = None
for r in bx:
    # 跳过明显 OCR 噪声（版心回号不会比 33 大太多，且不会在相邻页大幅跳变）
    v = r["v"]
    mark = ""
    if prev is not None and v is not None:
        if v < prev[1]:
            mark = "  <== 下降(疑似噪声)"
        elif v > prev[1] + 1:
            mark = "  <== 跳升 %d->%d，中间可能漏 %d 回" % (prev[1], v, v - prev[1] - 1)
    print("  p%-5d %-5s %-8s = %-4s%s" % (r["page"], r["zone"], r["raw"], v, mark))
    if v is not None:
        prev = (r["page"], v)
