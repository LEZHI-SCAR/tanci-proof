# -*- coding: utf-8 -*-
"""回目序列重建 v3（最终方案）

可靠性阶梯
----------
1. **目录联句锚点**（最强）：目录 24 块 -> 正文 25 个位置，页序即回序
2. **正文「第X回」+ 联句**（次强）：标题文本 + 紧随的 7 字句
3. **纯「第X回」标题**（弱）：可能数字误识，但位置有效
4. **版心带内的「第X回」**（噪声）：书眉误识，一律剔除

全书真回目 = 严格递增 1..N（N 由锚点与目录交叉确定）
"""
import os, sys, re, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from hui_global import RE_HUI
import huifix

base = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\book_base.json", encoding="utf-8"))
pages = [(p["p"], p["u"]) for p in base["pages"]]
anc = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\hui_anchor2.json", encoding="utf-8"))

HAN = set("　 \t")
def hanlen(s):
    return len([c for c in s if c.strip() and c not in HAN])

# ---------- 1. 目录块 -> 目录标题（原文 + 推断真值） ----------
toc_blocks = anc["toc_blocks"]
# 目录标题按顺序对应：blk0->第1回, blk1->第2回 ...（目录跳号是 OCR 漏字造成，
# 但目录块本身是连续的，所以块序 = 真回序）
print("=" * 76)
print("目录块序 -> 推断真回目（目录 OCR 数字不可靠，用块序为准）")
print("=" * 76)
for b in toc_blocks:
    print("  blk%-3d  OCR标题=%-12s  联句: %s"
          % (b["seq"], b["title"], " / ".join(b["lian7"])))

# ---------- 2. 收集正文所有「第X回」候选（版心带外） ----------
cands = []
for pno, units in pages:
    if pno < 12:
        continue
    n = len(units)
    for i, u in enumerate(units):
        if i < 2 or i >= n - 2:
            continue
        s = u.strip()
        m = RE_HUI.match(s)
        if not m:
            continue
        nxt = units[i + 1].strip() if i + 1 < n else ""
        cands.append({"page": pno, "idx": i, "n": n, "text": s,
                      "digits": m.group(1), "nxt": nxt, "nxt_len": hanlen(nxt)})

print()
print("版心带外「第X回」候选: %d" % len(cands))

# ---------- 3. 目录联句 -> 正文锚点（建立 blk -> page 映射） ----------
blk_page = {}
for m in anc["matches"]:
    blk_page.setdefault(m["seq"], []).append((m["page"], m["idx"], m["sc"]))
anchor_pages = sorted(set(p for v in blk_page.values() for p, _, _ in v))
print("目录联句锚定页: %d 个 -> %s" % (len(anchor_pages), anchor_pages))

# ---------- 4. 回目标题候选（带联句者可信） ----------
def near_anchor(pno):
    """该页是否与某个目录锚点页邻近（±2 页）"""
    return any(abs(pno - a) <= 2 for a in anchor_pages)

strong = [c for c in cands if 6 <= c["nxt_len"] <= 8]
weak = [c for c in cands if not (6 <= c["nxt_len"] <= 8)]
print("带联句(强): %d   无联句(弱): %d" % (len(strong), len(weak)))

print()
print("=" * 76)
print("强候选（带七字联句）按页序 —— 这些是真回目")
print("=" * 76)
for c in sorted(strong, key=lambda x: (x["page"], x["idx"])):
    mark = "★目录锚点" if near_anchor(c["page"]) else ""
    print("  p%-5d [%3d/%3d] %-14s -> %-16s %s"
          % (c["page"], c["idx"], c["n"], c["text"], c["nxt"][:14], mark))

# ---------- 5. 用目录锚点给强候选赋真回号 ----------
# 目录块序 blk0..blk23 -> 若目录块完整则对应第 1..24 回
# 但目录有漏（blk6/9/10/14/22 缺失），需要用正文自身的严格递增补
print()
print("=" * 76)
print("目录锚点 vs 正文强候选 对齐（找漏/多）")
print("=" * 76)
srt = sorted(strong, key=lambda x: (x["page"], x["idx"]))
for i, c in enumerate(srt):
    print("  #%-3d p%-5d %-14s %s" % (i, c["page"], c["text"],
                                      "目录锚点" if near_anchor(c["page"]) else ""))
