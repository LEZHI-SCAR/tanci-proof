# -*- coding: utf-8 -*-
"""全书回号重建 v7 —— 三源证据联合定序。

证据
----
E1 正文强锚（24）：回目行 + 紧接七字联句，位置 = 回目起始页（最可靠）
E2 版心回号（88）：该页所属回号（最密，OCR 有噪声）
E3 目录联句（38）：目录中每回的联句，模糊匹配正文（用于填补 E1 漏检）

已知结论（实测）
--------------
* 强锚 24 个，按页序对应回号 1,2,3,... 但中间缺了若干回
* 缺失回的位置由「相邻两锚点的页间隔 ÷ 中位间隔」推算
* 全书至少 33 回（p1271 版心=三十三回，p1286 版心=三十三回）

判定流程
--------
1. 取 24 个强锚，按页序编号（暂时序号 s = 1..24）
2. 用版心回号反推真实回号：
   对每个区间内的版心观测，取该观测值与「区间序号 ± 2」中最接近的
   -> 得出区间真实回号
3. 真实回号序列必须单调递增，用 DP 平滑
4. 缺口回（真实回号跳号处）在区间内用版心投票定位具体页
"""
import os, sys, re, json, collections, statistics
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from hui_global import RE_HUI
import huifix

base = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\book_base.json", encoding="utf-8"))
pages = [(p["p"], p["u"]) for p in base["pages"]]

PUNCT = "，。！？、；：　 \t"
def hanlen(s):
    return len([c for c in s if c.strip() and c not in PUNCT])
def cn2int(d):
    try:
        return huifix.cn_to_int(d)
    except Exception:
        return None

strong, banxin = [], []
for pno, units in pages:
    if pno < 12:
        continue
    n = len(units)
    for i, u in enumerate(units):
        s = u.strip()
        m = RE_HUI.match(s)
        if not m:
            continue
        if i < 3 or i >= n - 3:
            banxin.append({"page": pno, "zone": "head" if i < 3 else "tail",
                           "raw": m.group(1), "v": cn2int(m.group(1))})
        else:
            nxt = units[i + 1].strip() if i + 1 < n else ""
            if 6 <= hanlen(nxt) <= 8:
                strong.append({"page": pno, "idx": i, "raw": m.group(1),
                               "v": cn2int(m.group(1))})
strong.sort(key=lambda x: (x["page"], x["idx"]))
banxin.sort(key=lambda x: x["page"])

# 原始第X回候选（含版心），用于最终写入
allh = {}
for pno, units in pages:
    if pno < 12:
        continue
    n = len(units)
    for i, u in enumerate(units):
        s = u.strip()
        m = RE_HUI.match(s)
        if m:
            allh.setdefault(pno, []).append({"idx": i, "n": n, "raw": m.group(1),
                                             "v": cn2int(m.group(1)),
                                             "zone": "head" if i < 3 else ("tail" if i >= n - 3 else "mid")})

print("=" * 92)
print("强锚序列（原序）与逐锚的版心投票")
print("=" * 92)
bounds = [s["page"] for s in strong] + [10 ** 9]
rows = []
for i, s in enumerate(strong):
    lo, hi = s["page"], bounds[i + 1]
    votes = collections.Counter()
    for b in banxin:
        if lo <= b["page"] < hi and b["v"]:
            votes[b["v"]] += 1
    # 候选真实回号：锚点序号 i+1 附近，与版心票吻合的
    cand = sorted(votes.items(), key=lambda x: -x[1])
    best = None
    for v, c in cand:
        if abs(v - (i + 1)) <= 6:
            best = v if best is None or c > votes[best] else best
    rows.append({"i": i + 1, "page": s["page"], "raw": s["raw"], "v": s["v"],
                 "votes": dict(votes), "best": best,
                 "range": (lo, hi - 1), "idx": s["idx"], "n": len(pages and [u for p, u in pages if p == s["page"]][0])})
    print("  #%-3d p%-5d 原文=%-9s 版心票=%-30s 推定回号=%s"
          % (i + 1, s["page"], s["raw"], str(dict(votes.most_common(5))), best))

json.dump({"strong": strong, "banxin": banxin, "rows": rows},
          open(r"D:\Program Files\WorkBuddy\bshtmp\work\hui_rows.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
