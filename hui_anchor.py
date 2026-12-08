# -*- coding: utf-8 -*-
"""从目录页抽取「回目联句池」，再到正文中定位回目题位置。"""
import os, sys, re, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from hui_global import RE_HUI

base = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\book_base.json", encoding="utf-8"))
pages = [(p["p"], p["u"]) for p in base["pages"]]
toc = {p: u for p, u in pages if p in (10, 11)}

# ---- 1. 目录页：切出「回目标题」块，每块 = (目录原文标题, 后续联句行列表) ----
toc_blocks = []          # 顺序即为目录中出现的次序
for p in (10, 11):
    units = toc[p]
    i = 0
    while i < len(units):
        t = units[i].strip()
        if RE_HUI.match(t):
            lian = []
            j = i + 1
            while j < len(units):
                u = units[j].strip()
                if RE_HUI.match(u):
                    break
                if u:
                    lian.append(u)
                j += 1
            toc_blocks.append({"page": p, "title": t, "lian": lian})
            i = j
        else:
            i += 1
# p11 开头的两行（续第十六回）合并进最后一块
if toc_blocks and toc_blocks[-1]["page"] == 10:
    orphan = [u.strip() for u in toc[11][:2] if u.strip()]
    if orphan:
        toc_blocks[-1]["lian"] += orphan

print("目录回目块: %d 个" % len(toc_blocks))
for k, b in enumerate(toc_blocks):
    print("  [%2d] p%d %-12s | %s" % (k, b["page"], b["title"], " / ".join(b["lian"])))

# ---- 2. 联句池：所有 7 字行 ----
pool = []
for k, b in enumerate(toc_blocks):
    for L in b["lian"]:
        if len([c for c in L if c.strip()]) == 7:
            pool.append({"blk": k, "text": L})
print("\n七字联句池: %d 条" % len(pool))


def han(s):
    return [c for c in s if not c.isspace()]


def sim(a, b):
    """字符集相似度：Jaccard on chars (允许 OCR 差异)"""
    A, B = set(a), set(b)
    if not A or not B:
        return 0.0
    return len(A & B) / len(A | B)


def sub_sim(a, b):
    """包含式匹配：a 是 b 的子串(近似)时给高分"""
    if a in b:
        return 1.0
    # 逐位相同计数
    same = sum(1 for x, y in zip(a, b) if x == y)
    return same / max(len(a), len(b))


# ---- 3. 正文定位 ----
hits = []
for pno, units in pages:
    if pno < 12:
        continue
    n = len(units)
    for i, u in enumerate(units):
        t = u.strip()
        m = RE_HUI.match(t)
        if not m:
            continue
        rel = (i / (n - 1)) if n > 1 else 0.0
        nxt = units[i + 1].strip() if i + 1 < n else ""
        nh = han(nxt)
        best = None
        for pl in pool:
            s = max(sim(pl["text"], nxt), sub_sim(pl["text"], nxt))
            if best is None or s > best[0]:
                best = (s, pl["blk"], pl["text"])
        hits.append({"page": pno, "idx": i, "n": n, "rel": rel, "text": t,
                     "digits": m.group(1), "nxt": nxt, "nxt_len": len(nh),
                     "match": best[0] if best else 0.0,
                     "blk": best[1] if best else -1,
                     "pool_text": best[2] if best else ""})

json.dump({"toc_blocks": toc_blocks, "hits": hits},
          open(r"D:\Program Files\WorkBuddy\bshtmp\work\hui_anchor.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)

print("\n" + "=" * 78)
print("正文匹配度 >= 0.6 的候选（按页序）")
print("=" * 78)
for h in hits:
    if h["match"] >= 0.6:
        print("p%-5d rel=%-6.3f %-12s -> %-9s | 池[%-2d]%s (sim %.2f)"
              % (h["page"], h["rel"], h["text"], h["nxt"][:8], h["blk"], h["pool_text"][:8], h["match"]))
