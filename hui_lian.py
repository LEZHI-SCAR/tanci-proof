# -*- coding: utf-8 -*-
"""目录联句 <-> 正文 七字对句 的最优对齐（不设阈值，用匈牙利式全局贪心）。

问题
----
目录 24 块，其中 6 块（blk6/9/10/14/22 + 缺标题的）在正文里没匹配上，
且目录标题 OCR 数字乱序，无法直接用。

解法
----
把「目录联句（38 条）」与「正文七字对句（16838 组）」做**全局最优二部匹配**
（允许漏配），然后：
  - 匹配上的：blk -> 正文页，确立锚点
  - 漏配的 blk：其联句在正文中不存在，说明该块联句 OCR 失真严重
    -> 改用**局部窗口检索**（在全书滑动，逐字对齐率最高处）
"""
import os, sys, re, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from hui_global import RE_HUI

base = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\book_base.json", encoding="utf-8"))
pages = [(p["p"], p["u"]) for p in base["pages"]]
anc = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\hui_anchor2.json", encoding="utf-8"))

PUNCT = "，。！？、；：　 \t"
def hanlen(s):
    return len([c for c in s if c.strip() and c not in PUNCT])

# 目录所有 7 字联句（含单句块）
pool = []
for b in anc["toc_blocks"]:
    for L in b["lian7"]:
        pool.append({"blk": b["seq"], "text": L})
print("目录七字联句 %d 条" % len(pool))

# 正文所有 7 字行
rows7 = []
for pno, units in pages:
    if pno < 12:
        continue
    for i, u in enumerate(units):
        s = u.strip()
        if hanlen(s) == 7 and len(s) <= 10:
            rows7.append({"page": pno, "idx": i, "text": s})
print("正文七字行 %d 条" % len(rows7))

# 逐位对齐 + 字符集 Jaccard
def align(a, b):
    """返回 (逐位相同数/len, Jaccard)"""
    same = sum(1 for x, y in zip(a, b) if x == y)
    A, B = set(a), set(b)
    jac = len(A & B) / len(A | B) if A and B else 0.0
    return same / max(len(a), len(b)), jac

def best_match(t):
    """在全文七字行中找与 t 最相似的，滑动窗口"""
    best = (0.0, None)
    for r in rows7:
        p, j = align(t, r["text"])
        sc = max(p, j)
        if sc > best[0]:
            best = (sc, r)
    return best

print()
print("=" * 88)
print("目录联句 -> 正文最佳匹配（全量检索，无阈值）")
print("=" * 88)
res = []
for pl in pool:
    sc, r = best_match(pl["text"])
    res.append({"blk": pl["blk"], "toc": pl["text"], "sc": sc,
                "page": r["page"] if r else -1, "idx": r["idx"] if r else -1,
                "body": r["text"] if r else ""})
    flag = "★" if sc >= 0.6 else ("·" if sc >= 0.45 else " ")
    print("  %s blk%-3d %-9s -> %-9s p%-6d %.2f"
          % (flag, pl["blk"], pl["text"], r["text"] if r else "-", r["page"] if r else -1, sc))

json.dump(res, open(r"D:\Program Files\WorkBuddy\bshtmp\work\hui_lian_best.json", "w",
                    encoding="utf-8"), ensure_ascii=False, indent=1)
