# -*- coding: utf-8 -*-
"""**位并行 LCS 的正确性对拍**（随机串 vs 朴素 LCS 参考实现）。

位并行公式（Crochemore-Iliopoulos-Pinzon-Reid 2001）：
    V = (1<<lenB) - 1
    for c in A:
        U = V & PM[c]
        V = ((V + U) | (V - U)) & ((1<<lenB) - 1)
    LCS = lenB - popcount(V)

⚠️ 位宽必须**逐句**取 lenB（韵句长 3~7 不等），
   固定宽度会让进位污染高位 —— 本脚本专门覆盖这一点。

跑法（环境 A，有 numpy/opencc）：
  D:/Python/Python314/python.exe test_lhm_lcs_ref.py
"""
import os
import random
import sys

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_row7 import build_codes
from lhm_sim2 import sim_block_lcs


def lcs_ref(a, b):
    """朴素 LCS 长度（O(nm) DP），作为对照真值。"""
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0
    prev = [0] * (m + 1)
    for i in range(1, n + 1):
        cur = [0] * (m + 1)
        for j in range(1, m + 1):
            if a[i - 1] == b[j - 1]:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = cur[j - 1] if cur[j - 1] >= prev[j] else prev[j]
        prev = cur
    return prev[m]


def main():
    random.seed(20261030)
    ALPHA = "甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未"
    n_codes = len(ALPHA)
    bad = 0
    total = 0

    # ---- 1) 随机对拍：批量行 × 批量韵句，每句长度独立 ----
    for trial in range(300):
        nb = random.randint(1, 6)
        nv = random.randint(1, 8)
        rows = ["".join(random.choice(ALPHA) for _ in range(random.randint(1, 7)))
                for _ in range(nb)]
        verses = ["".join(random.choice(ALPHA) for _ in range(random.randint(1, 7)))
                  for _ in range(nv)]
        RB, RL, _ = build_codes(rows, -1, {c: i for i, c in enumerate(ALPHA)})
        VB, VL, _ = build_codes(verses, -1, {c: i for i, c in enumerate(ALPHA)})
        S = sim_block_lcs(RB, VB, RL, VL, "min", W=0, n_codes=n_codes)
        for i, r in enumerate(rows):
            for j, v in enumerate(verses):
                exp = lcs_ref(r, v)
                got = int(round(float(S[i, j]) * min(len(r), len(v))))
                total += 1
                if exp != got:
                    bad += 1
                    if bad <= 10:
                        print("  ✗ 行「%s」 韵句「%s」 参考LCS=%d 位并行=%d"
                              % (r, v, exp, got))

    print("=" * 70)
    print("随机对拍：%d 组，%s" % (total, "全部一致 ✓" if bad == 0 else "有 %d 处不一致 ✗" % bad))

    # ---- 2) 逐句位宽专项：同一行 vs 长度 1..7 的同前缀韵句 ----
    #    若位宽被固定成 7，进位会污染高位 ⇒ 这一组必错
    row = "甲乙丙丁戊"
    verses = ["甲乙丙丁戊"[:k] for k in range(1, 8)]
    RB, RL, _ = build_codes([row], -1, {c: i for i, c in enumerate(ALPHA)})
    VB, VL, _ = build_codes(verses, -1, {c: i for i, c in enumerate(ALPHA)})
    S = sim_block_lcs(RB, VB, RL, VL, "min", W=0, n_codes=n_codes)
    wbad = 0
    for j, v in enumerate(verses):
        exp = lcs_ref(row, v)
        got = int(round(float(S[0, j]) * min(len(row), len(v))))
        flag = "✓" if exp == got else "✗"
        if exp != got:
            wbad += 1
        print("    行「%s」 vs 韵句「%s」(len=%d) 参考=%d 位并行=%d %s"
              % (row, v, len(v), exp, got, flag))
    print("  逐句位宽专项：%s" % ("通过 ✓" if wbad == 0 else "失败 ✗"))

    # ---- 3) 带约束（W=1/2）单调性：LCS 带内匹配必须保序 ----
    print("\n  带约束（W=2）抽样：")
    for row, verse in [("姐笑言", "笑言姐姐莫生嗔"),
                       ("况执姐", "况有翠华大姐姐"),
                       ("查询娇女法回", "查询娇女法场回"),
                       ("试探又才式真", "试探文才武略真")]:
        # ★ 码表必须收录这批真实汉字，否则全判 -1 → 相似度恒为 0
        mp = {}
        for ch in (row + verse):
            if ch not in mp:
                mp[ch] = len(mp)
        RB, RL, _ = build_codes([row], -1, mp)
        VB, VL, _ = build_codes([verse], -1, mp)
        s0 = float(sim_block_lcs(RB, VB, RL, VL, "min", W=0, n_codes=len(mp))[0, 0])
        s2 = float(sim_block_lcs(RB, VB, RL, VL, "min", W=2, n_codes=len(mp))[0, 0])
        print("    「%s」vs「%s」  LCS(全) = %.3f   LCS(带W=2) = %.3f"
              % (row, verse, s0, s2))

    ok = (bad == 0 and wbad == 0)
    print("\n" + "=" * 70)
    print("结论：%s" % ("位并行 LCS 实现正确 ✓" if ok else "实现有误 ✗"))
    print("=" * 70)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
