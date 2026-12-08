# -*- coding: utf-8 -*-
"""全书回号重建 v6 —— 合并锚点 + 全局单调 DP。

锚点合并
--------
A. 正文强锚（24）：「第X回」+ 紧接 7 字联句 -> 该回起始页
B. 联句锚（18）：目录 7+7 对句在正文中的位置 -> 该回起始页（回目行在其前 1-2 unit）
C. 版心观测（88）：该页所属回号

最终序列求解
------------
真回号必须严格递增 1..N，且：
  - 每个锚点页恰好是一个回目的起点
  - 锚点原文回号若与位置冲突，以**位置序**为准（原文 OCR 噪声大）
  - 回号 = 锚点序号（1-based），前提是所有回都被检出

漏检补偿：用区间内版心投票 + 邻回间隔的整数倍关系定位缺失回
"""
import os, sys, re, json, collections, statistics
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from hui_global import RE_HUI
import huifix

base = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\book_base.json", encoding="utf-8"))
pages = [(p["p"], p["u"]) for p in base["pages"]]
anc = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\hui_anchor2.json", encoding="utf-8"))

PUNCT = "，。！？、；：　 \t"
def hanlen(s):
    return len([c for c in s if c.strip() and c not in PUNCT])
def cn2int(d):
    try:
        return huifix.cn_to_int(d)
    except Exception:
        return None

# ---------- 收集三类证据 ----------
strong = []   # (page, idx, raw, val)  正文回目行 + 七字联句
banxin = []   # (page, zone, raw, val) 版心回号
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
            zone = "head" if i < 3 else "tail"
            banxin.append((pno, zone, m.group(1), cn2int(m.group(1))))
        else:
            nxt = units[i + 1].strip() if i + 1 < n else ""
            if 6 <= hanlen(nxt) <= 8:
                strong.append((pno, i, m.group(1), cn2int(m.group(1))))

strong.sort(key=lambda x: (x[0], x[1]))
print("正文强锚 %d 个 / 版心观测 %d 条" % (len(strong), len(banxin)))

# ---------- 联句锚点 ----------
rows7 = []
for pno, units in pages:
    if pno < 12:
        continue
    n = len(units)
    for i, u in enumerate(units):
        s = u.strip()
        if hanlen(s) == 7 and len(s) <= 10:
            rows7.append((pno, i, n, s))
pairs = []
for a in range(len(rows7) - 1):
    p1, i1, n1, s1 = rows7[a]
    p2, i2, n2, s2 = rows7[a + 1]
    if p1 == p2 and i2 == i1 + 1:
        pairs.append((p1, i1, s1, s2))


def jac(a, b):
    A, B = set(a), set(b)
    return len(A & B) / len(A | B) if A and B else 0.0


def lcs(a, b):
    la, lb = len(a), len(b)
    dp = [0] * (lb + 1)
    for i in range(1, la + 1):
        prev = 0
        for j in range(1, lb + 1):
            tmp = dp[j]
            dp[j] = prev + 1 if a[i - 1] == b[j - 1] else max(dp[j], dp[j - 1])
            prev = tmp
    return dp[lb] / max(la, lb)


def score(a, b):
    return max(jac(a, b), lcs(a, b))


toc_pairs = []
for b in anc["toc_blocks"]:
    L = b["lian7"]
    if len(L) >= 2:
        toc_pairs.append((b["seq"], L[0], L[1]))
edges = []
for si, (seq, up, dn) in enumerate(toc_pairs):
    for pi, (pno, i, u, d) in enumerate(pairs):
        s = max(score(up, u), score(dn, d))
        if s >= 0.5:
            edges.append((s, si, pi))
edges.sort(reverse=True)
used_s, used_p = set(), set()
lian_anchor = []
for s, si, pi in edges:
    if si in used_s or pi in used_p:
        continue
    used_s.add(si); used_p.add(pi)
    lian_anchor.append((pairs[pi][0], toc_pairs[si][0]))
lian_anchor.sort()
lian_pages = set(p for p, _ in lian_anchor)
print("联句锚点 %d 个 -> 页 %s" % (len(lian_anchor), sorted(lian_pages)))

# ---------- 合并锚点页 ----------
anchor_pages = sorted(set([s[0] for s in strong]) | lian_pages)
print("合并锚点页 %d 个" % len(anchor_pages))

# ---------- 区间版心投票 ----------
bx = collections.defaultdict(list)
for pno, zone, raw, v in banxin:
    bx[pno].append((zone, raw, v))

print()
print("=" * 92)
print("锚点序列 + 区间版心投票")
print("=" * 92)
bounds = anchor_pages + [10 ** 9]
for i, p in enumerate(anchor_pages):
    lo, hi = p, bounds[i + 1]
    votes = collections.Counter()
    for pp in range(lo, hi):
        for zone, raw, v in bx.get(pp, []):
            if v:
                votes[v] += 1
    strong_at = [s for s in strong if s[0] == p]
    stxt = strong_at[0][2] if strong_at else ("联句锚" if p in lian_pages else "?")
    print("  #%-3d p%-5d 原文=%-9s 区间 p%d..p%d 版心票=%s"
          % (i + 1, p, stxt, lo, hi - 1, dict(votes.most_common(5))))
