# -*- coding: utf-8 -*-
"""全书回号重建 v8 —— 最终方案。

突破点
------
1. 目录块按**正文页序**重排后，块序 = 回序
2. 强锚（正文「第X回」+七字联句）24 个位置可靠
3. 两者按页序**归并**，得到完整回目次序
4. 回号 = 归并后的序号（1-based）

算法
----
把两个来源都投影到「页」轴上：
  SRC-A: 强锚页（24 个）
  SRC-B: 目录联句匹配页（19 个，>=0.5）
两者都是可靠的「回目起始页」指示。
归并后去重（同一回可能被两源同时命中），得到 N 个回目起始页。
N 即全书回数，回号 = 序号。

对每一回，还要确定：
  - 起始页 = 最小命中页
  - 起始 unit = 目录联句匹配位置 - 1（联句在回目行之后），或强锚位置
"""
import os, sys, re, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from hui_global import RE_HUI
import huifix

base = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\book_base.json", encoding="utf-8"))
pages = [(p["p"], p["u"]) for p in base["pages"]]
anc = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\hui_anchor2.json", encoding="utf-8"))
best = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\hui_lian_best.json", encoding="utf-8"))

PUNCT = "，。！？、；：　 \t"
def hanlen(s):
    return len([c for c in s if c.strip() and c not in PUNCT])
def cn2int(d):
    try:
        return huifix.cn_to_int(d)
    except Exception:
        return None

# ---------- SRC-A: 强锚 ----------
strong = []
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
            continue
        nxt = units[i + 1].strip() if i + 1 < n else ""
        if 6 <= hanlen(nxt) <= 8:
            strong.append({"page": pno, "idx": i, "raw": m.group(1),
                           "v": cn2int(m.group(1))})
strong.sort(key=lambda x: (x["page"], x["idx"]))

# ---------- SRC-B: 目录联句匹配 ----------
lian = [r for r in best if r["sc"] >= 0.5]
lian.sort(key=lambda r: r["page"])

# ---------- 归并 ----------
marks = []
for s in strong:
    marks.append({"page": s["page"], "src": "A", "raw": s["raw"], "idx": s["idx"],
                  "detail": "正文回目行"})
for r in lian:
    marks.append({"page": r["page"], "src": "B", "raw": "", "idx": r["idx"],
                  "detail": "目录联句「%s」->「%s」" % (r["toc"], r["body"])})
marks.sort(key=lambda m: (m["page"], m["idx"]))

# 合并同页标记（两源同时命中 = 同一回）
merged = []
for m in marks:
    if merged and merged[-1]["page"] == m["page"] and abs(merged[-1]["idx"] - m["idx"]) <= 3:
        merged[-1]["src"] += "+" + m["src"]
        merged[-1]["detail"] += " | " + m["detail"]
    else:
        merged.append(dict(m))

print("=" * 96)
print("归并后的回目次序（N=%d）" % len(merged))
print("=" * 96)
for i, m in enumerate(merged):
    print("  第%-3d回  p%-5d  src=%-4s  %s" % (i + 1, m["page"], m["src"], m["detail"][:60]))

json.dump(merged, open(r"D:\Program Files\WorkBuddy\bshtmp\work\hui_merged.json", "w",
                       encoding="utf-8"), ensure_ascii=False, indent=1)
