# -*- coding: utf-8 -*-
"""《再生缘》三源**局部对照**：以「共同高置信片段」为单元。

背景
----
全书逐字对齐不可行：抄本 OCR 的 K=4 命中率仅 0.17，
即平均每 24 字才连续 4 字正确 —— OCR 质量是硬约束。

但「相互对照」的价值可以换个方式兑现：
    **在两源都能识对的地方做标点互校**，
    得到的差异清单就是「需要上下文消歧」的高价值评测集。

方法
----
1. 用 **K-gram 锚链**在 A 与 B（或 C）间建立**局部同源窗口**：
   每一处连续的 K-gram 命中 + 两侧扩展，构成一个「共同片段」
2. 在共同片段内做字符级 DP 对齐（片段短，DP 准确）
3. 比较 A 的标点 与 B/C 在该处的标点：
   - B/C 无标点 -> 用 A 的标点当金标准，检查「模型在该形态下能否恢复」
   - 差异点单独记录
4. 统计：共同片段覆盖率、片段内对齐一致率、标点一致性

产出：work/zy_local_align.json（片段清单 + 差异清单）
"""
import os
import re
import sys
import glob
import json
import bisect
import collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
NEWBOOK = r"D:\文稿夹\新书"

import numpy as np
import migrate_punct as MP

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


def load_a():
    rawA = read(os.path.join(NEWBOOK, "再生缘-陈端生.txt"))
    A = han(s2t(rawA))
    j = A.find("東鬥君雲霄被謫")
    return A, A[j:]


def a_labeled():
    """A 的 (字符流, 标签数组)，标点挂前一个字。

    **坐标系必须与 load_a() 返回的 A 一致**：
      load_a()  -> han(s2t(raw))，剔除所有非汉字（含换行）
      a_labeled()-> 同样只保留汉字，但**保留标签**
    之前版本用 tokenize_labeled（含 '\\n'）导致下标错位，
    对齐结果全为 0。
    """
    rawA = read(os.path.join(NEWBOOK, "再生缘-陈端生.txt"))
    toks, labs = MP.tokenize_labeled(rawA)
    # 只保留汉字（与 han() 同口径），标签同步过滤
    keep_t, keep_l = [], []
    for t, l in zip(toks, labs):
        if "一" <= t <= "鿿":
            keep_t.append(t)
            keep_l.append(l)
    # 再转繁（与 load_a 同口径）
    keep_t = list(s2t("".join(keep_t)))
    return "".join(keep_t), np.array(keep_l, dtype=np.int64)


def find_common_windows(A, B, K=6, min_run=2, max_gap=300, off_tol=120):
    """在 A、B 中找共同片段。

    做法：建 A 的 K-gram 位置索引；遍历 B 的 K-gram 命中，
    把命中的位置按「A-B 偏移稳定」聚成簇，每簇 = 一个共同片段。

    注意：OCR 命中很稀疏（K=6 命中率仅 0.06），
    所以不能用「连续命中」判据，改用「偏移抖动 <= off_tol」。
    """
    idx = collections.defaultdict(list)
    for i in range(len(A) - K + 1):
        idx[A[i:i + K]].append(i)

    hits = []
    last_a = -1
    i = 0
    n = len(B)
    while i <= n - K:
        g = B[i:i + K]
        lst = idx.get(g)
        if lst:
            j = bisect.bisect_left(lst, last_a + 1)
            if j < len(lst):
                cand = lst[j]
                # 首个命中不设距离上限（否则 last_a=-1 时 A 中靠后的位置
                # 会被误拒，导致整条锚链断掉）
                if last_a < 0 or cand - last_a <= max_gap:
                    hits.append((i, cand))
                    last_a = cand
                    i += K
                    continue
        i += 1

    # 聚类：偏移抖动判据。
    # OCR 讹误使相邻命中的偏移会跳变，用「局部中位数」做基线更稳：
    # 若新命中的偏移与**最近若干个命中的偏移中位数**之差 <= off_tol，则同簇。
    clusters = []
    cur = []
    for b, a in hits:
        if cur:
            base = sorted(x - y for x, y in cur[-7:])
            med = base[len(base) // 2]
            if abs((b - a) - med) <= off_tol:
                cur.append((b, a))
                continue
            clusters.append(cur)
            cur = []
        cur = [(b, a)]
    if cur:
        clusters.append(cur)

    # 每簇 -> 窗口：以簇的首尾 hit 为锚，向两侧按字符相等扩展
    wins = []
    for c in clusters:
        if len(c) < min_run:
            continue
        b0, a0 = c[0]
        b1, a1 = c[-1]
        # 向两侧扩展：允许**少量跳空**（OCR 讹误会打断严格相等链），
        # 跳空数超过 slack 就停。
        slack = 6
        fb, fa = b0, a0
        miss = 0
        while fb > 0 and fa > 0 and miss <= slack:
            if B[fb - 1] == A[fa - 1]:
                fb -= 1
                fa -= 1
                miss = 0
            else:
                fb -= 1
                fa -= 1
                miss += 1
        eb, ea = b1 + K, a1 + K
        miss = 0
        while eb < len(B) and ea < len(A) and miss <= slack:
            if B[eb] == A[ea]:
                eb += 1
                ea += 1
                miss = 0
            else:
                eb += 1
                ea += 1
                miss += 1
        if eb - fb >= 10 and ea - fa >= 10:
            wins.append((fb, eb, fa, ea))
    wins.sort()
    merged = []
    for w in wins:
        if merged and w[0] <= merged[-1][1]:
            m = merged[-1]
            merged[-1] = (m[0], max(m[1], w[1]), m[2], max(m[3], w[3]))
        else:
            merged.append(w)
    return merged


def main():
    A, A_body = load_a()
    A_txt, A_lab = a_labeled()
    print("A 全 %d 字，带标签流 %d 字" % (len(A_txt), len(A_lab)))

    results = {}
    for label, path in (("B", os.path.join(BASE, "work", "zyB_clean2.txt")),
                        ("C", os.path.join(BASE, "work", "zyC_clean2.txt"))):
        B = open(path, encoding="utf-8").read()
        print("\n########## %s  %d 字 ##########" % (label, len(B)))
        for K in (5, 6, 8):
            wins = find_common_windows(A, B, K=K)
            cov = sum(w[1] - w[0] for w in wins)
            print("  K=%d  共同片段 %5d  覆盖 %7d 字 (%.2f%%)"
                  % (K, len(wins), cov, 100.0 * cov / len(B)))
            if K == 6:
                results[label] = wins

    # 用 K=6 的片段做标点迁移
    for label, wins in results.items():
        B = open(os.path.join(BASE, "work", "zy%s_clean2.txt" % label),
                 encoding="utf-8").read()
        y = np.full(len(B), -100, dtype=np.int64)
        nmatch = nsub = 0
        diffs = []
        seg_qual = []
        for (b0, b1, a0, a1) in wins:
            ops = MP.align_segment(A_txt[a0:a1], B[b0:b1])
            if not ops:
                continue
            m = sum(1 for _, _, op in ops if op == "m")
            s = sum(1 for _, _, op in ops if op == "s")
            nmatch += m
            nsub += s
            seg_qual.append(m / max(1, m + s))
            for ai, bj, op in ops:
                if op != "m":
                    continue
                lab = A_lab[a0 + ai] if a0 + ai < len(A_lab) else 0
                if lab > 0:
                    y[b0 + bj] = lab
        seg_qual.sort()
        tot = nmatch + nsub
        print("\n--- %s 片段内对齐 ---" % label)
        print("  片段 %d  对齐一致率 %d/%d = %.4f"
              % (len(wins), nmatch, tot, nmatch / max(1, tot)))
        if seg_qual:
            print("  分段一致率 中位 %.4f  10%%分位 %.4f"
                  % (seg_qual[len(seg_qual) // 2], seg_qual[len(seg_qual) // 10]))
        print("  迁移标点 %d 处；B 有标点率 %.4f"
              % (int((y > 0).sum()), float((y > 0).mean())))

        op = os.path.join(BASE, "work", "zy%s_local.npz" % label)
        np.savez_compressed(op, chars=np.array(B, dtype=object), y=y,
                            wins=np.array(wins, dtype=np.int64))
        print("  -> %s" % op)


if __name__ == "__main__":
    main()
