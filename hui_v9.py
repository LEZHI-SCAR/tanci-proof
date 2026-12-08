# -*- coding: utf-8 -*-
"""全书回数最终定案 v9 —— 三源交叉验证。

已确认的结构事实
----------------
1. 目录页（p10/p11）按回序列出 24 组「回目标题 + 七言联句」
   目录块的**页序位置**与正文回目次序一致（blk0..blk23 -> 第1..24回）
   但目录本身漏了若干回（OCR 丢标题行），故 blk 序 != 回号
2. 正文强锚 24 个：回目行 + 紧接七字联句，位置可靠
3. 版心每页印有该页回号（书名+卷次+回号），最密但含插图页噪声

用第 2 源（强锚）与第 1 源（目录联句）归并，得 28 个回目位置。
再用第 3 源（版心）在每个区间内投票验证，得到最终回号。
"""
import os, sys, re, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from hui_global import RE_HUI
import huifix

base = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\book_base.json", encoding="utf-8"))
pages = [(p["p"], p["u"]) for p in base["pages"]]
merged = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\hui_merged.json", encoding="utf-8"))

PUNCT = "，。！？、；：　 \t"
def hanlen(s):
    return len([c for c in s if c.strip() and c not in PUNCT])
def cn2int(d):
    try:
        return huifix.cn_to_int(d)
    except Exception:
        return None

# 版心观测
bx = collections.defaultdict(list)
for pno, units in pages:
    if pno < 12:
        continue
    n = len(units)
    for i, u in enumerate(units):
        s = u.strip()
        m = RE_HUI.match(s)
        if m and (i < 3 or i >= n - 3):
            bx[pno].append((i < 3 and "head" or "tail", m.group(1), cn2int(m.group(1))))

# 强锚原文回号
strong_raw = {}
for pno, units in pages:
    if pno < 12:
        continue
    n = len(units)
    for i, u in enumerate(units):
        if i < 3 or i >= n - 3:
            continue
        s = u.strip()
        m = RE_HUI.match(s)
        if m:
            nxt = units[i + 1].strip() if i + 1 < n else ""
            if 6 <= hanlen(nxt) <= 8:
                strong_raw[pno] = cn2int(m.group(1))

print("=" * 100)
print("最终回目序列（N=%d）" % len(merged))
print("=" * 100)
print("%-4s %-7s %-6s %-9s %-28s %s" % ("回号", "起始页", "来源", "锚点原文", "区间版心投票", "一致性"))
bounds = [m["page"] for m in merged] + [10 ** 9]
final = []
for i, m in enumerate(merged):
    lo, hi = m["page"], bounds[i + 1]
    votes = collections.Counter()
    for p in range(lo, hi):
        for z, raw, v in bx.get(p, []):
            if v:
                votes[v] += 1
    # 一致性判断
    note = ""
    cand = [v for v in votes if abs(v - (i + 1)) <= 3]
    if cand:
        top = max(cand, key=lambda v: votes[v])
        note = "版心支持第%d回" % top if votes[top] >= 2 else "版心弱支持%d" % top
    else:
        note = "版心无近邻票"
    print("%-6d p%-7d %-6s %-9s %-28s %s"
          % (i + 1, m["page"], m["src"], strong_raw.get(m["page"], "-"),
             str(dict(votes.most_common(4))), note))
    final.append({"hui": i + 1, "page": m["page"], "src": m["src"],
                  "raw": strong_raw.get(m["page"]), "votes": dict(votes)})

json.dump(final, open(r"D:\Program Files\WorkBuddy\bshtmp\work\hui_final_seq.json", "w",
                       encoding="utf-8"), ensure_ascii=False, indent=1)
