# -*- coding: utf-8 -*-
"""回目序列重建 v5 —— 以「联句对句」为锚。

弹词体例：每一回开头是
    第X回
    联句上句（7字）
    联句下句（7字）
随后才是正文。

因此：**「7字句 + 7字句」相邻出现的模式**是回目联句的语法标志。
正文也有大量七言句，但联句有额外特征：
  * 两个七字句**对仗**（词性/结构相近）
  * 出现在句读密集处（回目联句常独立成行）

实现：
  1. 全文抽取所有 7 字「整齐行」（unit 恰为 7 汉字）
  2. 找出相邻的 7+7 组合
  3. 用目录 24 组联句做模糊匹配，锚定已知回
  4. 未被目录覆盖的回目，用「序号+页序+版心投票」综合判定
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

# ---------- 1. 全文七字整齐行 ----------
rows7 = []
for pno, units in pages:
    if pno < 12:
        continue
    n = len(units)
    for i, u in enumerate(units):
        s = u.strip()
        if hanlen(s) == 7 and len(s) <= 10:
            rows7.append((pno, i, n, s))
print("七字整齐行: %d" % len(rows7))

# ---------- 2. 相邻 7+7 对句 ----------
pairs = []
for a in range(len(rows7) - 1):
    p1, i1, n1, s1 = rows7[a]
    p2, i2, n2, s2 = rows7[a + 1]
    if p1 == p2 and i2 == i1 + 1:
        pairs.append((p1, i1, s1, s2))
print("相邻7+7对句: %d" % len(pairs))

# ---------- 3. 与目录联句模糊匹配 ----------
toc_pairs = []
for b in anc["toc_blocks"]:
    L = b["lian7"]
    if len(L) >= 2:
        toc_pairs.append((b["seq"], L[0], L[1]))
    elif len(L) == 1:
        toc_pairs.append((b["seq"], L[0], None))
print("目录联句组: %d (其中双句 %d)" % (len(toc_pairs), sum(1 for t in toc_pairs if t[2])))


def jac(a, b):
    A, B = set(a), set(b)
    return len(A & B) / len(A | B) if A and B else 0.0


def lcs(a, b):
    """最长公共子序列比"""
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


# 建立目录联句 -> 正文对句 的全局最优匹配
edges = []
for si, (seq, up, dn) in enumerate(toc_pairs):
    for pi, (pno, i, u, d) in enumerate(pairs):
        s = score(up, u) if up else 0
        if dn:
            s = max(s, score(dn, d))
        if s >= 0.5:
            edges.append((s, si, pi))
edges.sort(reverse=True)
used_s, used_p = set(), set()
match = []
for s, si, pi in edges:
    if si in used_s or pi in used_p:
        continue
    used_s.add(si); used_p.add(pi)
    match.append((s, si, pi))
match.sort(key=lambda x: x[2])
print("匹配: %d / %d" % (len(match), len(toc_pairs)))
print()
print("%-6s %-10s %-10s %-6s %s" % ("blk", "目录上句", "正文上句", "页", "下句"))
for s, si, pi in match:
    seq, up, dn = toc_pairs[si]
    pno, i, u, d = pairs[pi]
    print("blk%-4d %-10s %-10s p%-5d %s (%.2f)" % (seq, up or "-", u, pno, d, s))
