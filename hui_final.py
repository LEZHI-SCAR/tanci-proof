# -*- coding: utf-8 -*-
"""全书回号重建（最终算法）。

数据源与可靠度
--------------
A. **正文回目行**（mid 区带 + 后接七字联句）：24 处，回目起始页，最可靠
B. **版心回号**（head/tail 区带）：88 处，该页所属回目，最密但 OCR 噪声大
C. **目录联句锚点**：19 个页，确认回目起始位置

核心约束
--------
1. 回号随页序**严格递增**
2. 同一回的所有观测（正文行 + 版心）必须落在同一回号上
3. 相邻回号连续（本书无跳回）
4. 版心观测仅作「投票」，不单独决定

输出：回号 -> (起始页, 观测明细)
"""
import os, sys, re, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from hui_global import RE_HUI
import huifix

base = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\book_base.json", encoding="utf-8"))
pages = [(p["p"], p["u"]) for p in base["pages"]]
obs = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\hui_obs.json", encoding="utf-8"))
anc = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\hui_anchor2.json", encoding="utf-8"))

MAXH = 60


def parse_digits(d):
    """'十一一1' / '十三' -> int（尽力解析）"""
    try:
        v = huifix.cn_to_int(d)
        if v:
            return v
    except Exception:
        pass
    return None


# ---------- 构造观测点 ----------
# 每条观测： (page, kind, raw_digits, value_or_None, weight)
points = []
for pstr, lst in obs.items():
    pno = int(pstr)
    for x in lst:
        v = parse_digits(x["digits"])
        if x["zone"] == "mid":
            # 正文回目行：后接 7 字联句才可信
            nl = len([c for c in x["nxt"] if c.strip()])
            w = 3.0 if 6 <= nl <= 8 else 0.6
            kind = "title"
        else:
            w = 1.0
            kind = "banxin"
        points.append({"page": pno, "kind": kind, "raw": x["digits"], "v": v, "w": w})

points.sort(key=lambda p: p["page"])

# ---------- 目录锚点：确认哪些 mid 观测是回目起始 ----------
anchor_pages = collections.defaultdict(list)
for m in anc["matches"]:
    anchor_pages[m["page"]].append(m["seq"])
# 联句匹配到的正文行所在页 = 该回的起始页（回目行就在其前 1-2 个 unit）
toc_seq_of = {}
for m in anc["matches"]:
    toc_seq_of[(m["page"], m["idx"])] = m["seq"]

print("观测点: %d (title=%d, banxin=%d)"
      % (len(points), sum(1 for p in points if p["kind"] == "title"),
         sum(1 for p in points if p["kind"] == "banxin")))

# ---------- 关键：把 mid 回目行按页归组，得到「回目起始页候选」 ----------
title_pts = [p for p in points if p["kind"] == "title" and p["w"] >= 3.0]
print("可信回目行: %d" % len(title_pts))

# 用目录锚点验证：目录块序 -> 回号 = 块序+1（目录 24 块对应第 1..24 回）
# 正文锚点页按序 -> 目录块 seq 也是按序的
print()
print("=" * 78)
print("目录锚点 -> 推断回号（blk seq + 1）")
print("=" * 78)
m = anc["matches"]
m.sort(key=lambda x: x["page"])
for x in m:
    print("  p%-5d blk%-3d -> 推断第 %d 回   正文: %s" % (x["page"], x["seq"], x["seq"] + 1, x["body"]))
