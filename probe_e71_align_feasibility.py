# -*- coding: utf-8 -*-
"""E-71 探针：《再造天》双源（道光本成品 × 石印绘图本新OCR）全局对齐可行性。

背景
----
E-68 §2.6 实测两源全量 4-gram 命中仅 3.5%/3.8% —— 双侧都是噪声 OCR
（道光本成品讹字率显著更高）。天雨花双源管线的 6-gram 唯一锚点在这里
大概率失效，必须先验证：**锚点密度够不够撑起全书对齐链**。

方法（与 build_tyh_dual2 同构，阈值放宽）
----
1. 汉字流（双侧去标点）；
2. 取**双侧唯一**的 n-gram（n=4,5,6 逐级）为锚候选：4-gram 在 170K 字里
   唯一性不足时升 5/6；
3. 候选对做 **LIS（最长递增子序列）**保序 ⇒ 锚链；
4. 报告：锚点数、双侧覆盖率（被锚点夹住的字数占比）、最大空洞、
   相邻锚点间隔分布。

判据（事先定好，防自证）
----
- 锚点数 ≥ 300 且 道光本侧覆盖率 ≥ 50% ⇒ 可行，进 E-71 主体；
- 否则 ⇒ 全书对齐不可行，降级为「卷级/段级抽样对校」。
"""
import re
import sys
from collections import Counter

HAN = re.compile(r"[\u4e00-\u9fff]")

DG = r"D:\文稿夹\新书\再造天-機械校對版.txt"      # 道光本成品（脊）
SH = r"D:\Program Files\WorkBuddy\bshtmp\work\zt_sh_text_plain.txt"  # 绘图本


def han_stream(p):
    return "".join(HAN.findall(open(p, encoding="utf-8").read()))


def unique_ngrams(s, n):
    c = Counter(s[i:i + n] for i in range(len(s) - n + 1))
    pos = {}
    for i in range(len(s) - n + 1):
        g = s[i:i + n]
        if c[g] == 1:
            pos.setdefault(g, []).append(i)
    return {g: v[0] for g, v in pos.items()}


def lis(pairs):
    """pairs=[(a,b)] 按 a 排序求 b 的最长递增子序列，返回选中的 pair 下标。"""
    pairs = sorted(pairs)
    import bisect
    tails, tail_idx, prev = [], [], []
    for k, (a, b) in enumerate(pairs):
        p = bisect.bisect_left(tails, b)
        if p == len(tails):
            tails.append(b); tail_idx.append(k); prev.append(-1)
        else:
            tails[p] = b; tail_idx[p] = k; prev.append(tail_idx[p - 1] if p else -1)
    out = []
    k = tail_idx[-1] if tail_idx else -1
    while k != -1:
        out.append(pairs[k]); k = prev[k]
    return out[::-1]


def main():
    dg = han_stream(DG)
    sh = han_stream(SH)
    print("道光本 %d 字 | 绘图本 %d 字" % (len(dg), len(sh)))

    for n in (6, 5, 4):
        u_dg = unique_ngrams(dg, n)
        u_sh = unique_ngrams(sh, n)
        both = set(u_dg) & set(u_sh)
        pairs = [(u_dg[g], u_sh[g]) for g in both]
        chain = lis(pairs)
        cov = 0
        gaps = []
        for (a1, b1), (a2, b2) in zip(chain[:-1], chain[1:]):
            cov += max(0, a2 - a1)
            gaps.append(a2 - a1)
        cov = 100.0 * cov / max(1, len(dg))
        gaps.sort()
        print("n=%d: 双侧唯一∩=%d  LIS链=%d  道光本覆盖率=%.1f%%  "
              "间隔中位=%d  P90=%d  最大=%d"
              % (n, len(both), len(chain), cov,
                 gaps[len(gaps) // 2] if gaps else -1,
                 gaps[int(len(gaps) * 0.9)] if gaps else -1,
                 gaps[-1] if gaps else -1))
        if n == 4:
            # 抽 5 个锚看内容对不对（人工核验锚是真对应而非巧合）
            step = max(1, len(chain) // 5)
            for a, b in chain[::step][:5]:
                print("   锚 dg@%d『%s』↔ sh@%d『%s』"
                      % (a, dg[a:a + 12], b, sh[b:b + 12]))


if __name__ == "__main__":
    main()
