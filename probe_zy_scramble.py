# -*- coding: utf-8 -*-
"""诊断：竖排列错位的**具体形态**。

观察到 A@60000 样本里：
  A: 風霜若然有日朝天子忠孝雙全姓字香豪傑言完施禮畢少華稱謝大恩長呂忠復又參公子叩首連
  O: 风霜君話有日朝天子忠孝双全姓少华称大思光豪蝶言完苑礼旱子香吕忠又泰爾称罪廿莫深当

关键词序一致（「風霜」→「有日朝天子忠孝雙全」→ ... →「呂忠」→「又」），
但中段字符被打乱。猜测：**竖排每列 ~N 字，OCR 按列输出时把列内/列间
交错**。也可能是「双行/夹注」版式被 OCR 平铺。

验证方法：把 A 段和 O 段各自切成「每列 k 字」的竖列，
          看是否 O 的某列 ≈ A 的某列（或 A 两列的交错）。
"""
import os
import re
import sys
import glob
import json
import collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
NEWBOOK = r"D:\文稿夹\新书"

try:
    import opencc
    CC = opencc.OpenCC("s2t")
except Exception:
    CC = None

RE_HAN = re.compile(r"[一-鿿]")


def read(p):
    return open(p, encoding="utf-8", errors="ignore").read()


def s2t(s):
    return CC.convert(s) if CC else s


def han(s):
    return "".join(c for c in s if "一" <= c <= "鿿")


def _num(p):
    m = re.search(r"(\d+)", os.path.basename(p))
    return int(m.group(1)) if m else 9999


def pages_of(p):
    raw = read(p)
    segs = re.split(r"=+\s*第\s*\d+\s*页\s*=+", raw)
    out = []
    for i, s in enumerate(segs):
        ls = [ln for ln in s.split("\n") if RE_HAN.search(ln)]
        out.append((i, "".join(ls)))
    return out


def source_text(files):
    parts, marks, pos = [], [], 0
    for p in files:
        for pno, t in pages_of(p):
            if not t:
                continue
            marks.append((os.path.basename(p), pno, pos))
            parts.append(t)
            pos += len(t)
    return "".join(parts), marks


A_S = "風霜若然有日朝天子忠孝雙全姓字香豪傑言完施禮畢少華稱謝大恩長呂忠復又參公子叩首連"
O_S = "风霜君話有日朝天子忠孝双全姓少华称大思光豪蝶言完苑礼旱子香吕忠又泰爾称罪廿莫深当"

# 转繁以便比对
A_T = s2t(A_S)
O_T = s2t(O_S)
print("A(繁):", A_T)
print("O(繁):", O_T)
print()

# 逐字符最长公共子序列，输出对齐轨迹
n, m = len(A_T), len(O_T)
dp = [[0] * (m + 1) for _ in range(n + 1)]
for i in range(n - 1, -1, -1):
    for j in range(m - 1, -1, -1):
        if A_T[i] == O_T[j]:
            dp[i][j] = dp[i + 1][j + 1] + 1
        else:
            dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])
print("LCS 长度:", dp[0][0], "/ A:%d O:%d" % (n, m))

i = j = 0
traj = []
while i < n and j < m:
    if A_T[i] == O_T[j]:
        traj.append((i, j))
        i += 1
        j += 1
    elif dp[i + 1][j] >= dp[i][j + 1]:
        i += 1
    else:
        j += 1
print("匹配对 %d" % len(traj))
print("轨迹 (A_idx, O_idx, 差值):")
for a, b in traj:
    print("   A%-3d O%-3d  d=%-4d  %s / %s" % (a, b, b - a, A_T[a], O_T[b]))

# 检查是否「列错位」：把 A 按 k 字切列
print()
print("=== 若 A 按 k 字切列，O 是否是 A 各列的交错 ===")
for k in (8, 9, 10, 11, 12):
    cols = [A_T[i:i + k] for i in range(0, len(A_T), k)]
    # 尝试：O 是否等于 cols 按某顺序交错
    # 简化：看 O 的每个长度为 k 的块，与 A 哪些列的字符多重集接近
    best = 0
    for oi in range(0, len(O_T) - k + 1):
        ob = collections.Counter(O_T[oi:oi + k])
        for ci, col in enumerate(cols):
            cb = collections.Counter(col)
            sim = sum((ob & cb).values()) / max(1, len(col))
            best = max(best, sim)
    print("  k=%2d  O块与A列的最佳字符重合率 %.3f" % (k, best))
