# -*- coding: utf-8 -*-
"""回目锚点 v2：目录联句池 × 正文 双向全局最优匹配。

思路
----
弹词体例：每一回开头是「第X回」+ 两句七言回目联句。
目录页给出 24 条回目的联句（OCR 有缺漏），正文对应处也出现同样的联句。
用字符集相似度做「目录联句 <-> 正文行」的最大权二部匹配，
即可把目录中的每一回锚定到正文的具体位置。
"""
import os, sys, re, json, collections, itertools
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from hui_global import RE_HUI

base = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\book_base.json", encoding="utf-8"))
pages = [(p["p"], p["u"]) for p in base["pages"]]
toc = {p: u for p, u in pages if p in (10, 11)}

# ---------- 目录块 ----------
toc_blocks = []
for p in (10, 11):
    units = toc[p]
    i = 0
    while i < len(units):
        t = units[i].strip()
        if RE_HUI.match(t):
            lian, j = [], i + 1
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
if toc_blocks and toc_blocks[-1]["page"] == 10:
    orph = [u.strip() for u in toc[11][:2] if u.strip()]
    if orph:
        toc_blocks[-1]["lian"] += orph

# 目录块按序重编号（目录 OCR 跳号严重，用顺序号作临时 ID）
for k, b in enumerate(toc_blocks):
    b["seq"] = k
    b["lian7"] = [L for L in b["lian"] if len([c for c in L if c.strip()]) == 7]

# ---------- 正文候选行（版心带外、长度 6-8 字的整行） ----------
HAN = set("　 \t")
def hanlen(s):
    return len([c for c in s if c.strip() and c not in HAN])

body_lines = []      # (page, idx, n, text)
for pno, units in pages:
    if pno < 12:
        continue
    n = len(units)
    for i, u in enumerate(units):
        if i < 2 or i >= n - 2:
            continue
        s = u.strip()
        if 5 <= hanlen(s) <= 9:
            body_lines.append((pno, i, n, s))

print("正文 5-9 字整行候选: %d" % len(body_lines))


def jac(a, b):
    A, B = set(a), set(b)
    return len(A & B) / len(A | B) if A and B else 0.0


def pos_sim(a, b):
    """位置对齐相似：相同位置的字占比（容忍 OCR 换字但容忍不了换序）"""
    if len(a) != len(b):
        return 0.0
    return sum(1 for x, y in zip(a, b) if x == y) / len(a)


def score(a, b):
    return max(jac(a, b), pos_sim(a, b))


# ---------- 相似度矩阵 ----------
pool = []   # (blk_seq, text)
for b in toc_blocks:
    for L in b["lian7"]:
        pool.append((b["seq"], L))

edges = []
for bi, bs in enumerate(pool):
    for li, (pno, idx, n, s) in enumerate(body_lines):
        sc = score(bs[1], s)
        if sc >= 0.55:
            edges.append((sc, bi, li))
edges.sort(reverse=True)
print("相似边: %d" % len(edges))

# ---------- 贪心全局匹配（一行一回、一回一行） ----------
used_b, used_l = set(), set()
matches = []
for sc, bi, li in edges:
    if bi in used_b or li in used_l:
        continue
    used_b.add(bi); used_l.add(li)
    matches.append((sc, bi, li))
matches.sort(key=lambda x: x[2])
print("匹配数: %d / 目录联句 %d\n" % (len(matches), len(pool)))

print("%-6s %-4s %-9s %-9s %s" % ("block", "seq", "目录联句", "正文", "页/位"))
by_blk = collections.defaultdict(list)
for sc, bi, li in matches:
    by_blk[pool[bi][0]].append((sc, pool[bi][1], body_lines[li]))
for seq in sorted(by_blk):
    b = toc_blocks[seq]
    for sc, lt, (pno, idx, n, s) in by_blk[seq]:
        print("blk%-3d %-4d %-9s %-9s p%-5d [%d/%d] %.2f"
              % (seq, seq, lt, s, pno, idx, n, sc))

json.dump({"toc_blocks": toc_blocks,
           "matches": [{"seq": pool[bi][0], "toc": pool[bi][1],
                        "page": body_lines[li][0], "idx": body_lines[li][1],
                        "n": body_lines[li][2], "body": body_lines[li][3], "sc": sc}
                       for sc, bi, li in matches]},
          open(r"D:\Program Files\WorkBuddy\bshtmp\work\hui_anchor2.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
