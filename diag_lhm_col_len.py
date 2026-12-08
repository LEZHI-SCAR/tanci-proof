# -*- coding: utf-8 -*-
"""诊断誊印列的长度分布与「合并列」的实际形态。

要回答三个问题：
  1. 誊印侧一行（列）有多少字？分布如何？
  2. 一行里到底装了几句话？「按 7 字切」是否成立？
  3. 1998 侧韵句与誊印列的**数量比**是多少？
     （决定"一列一句"还是"一列多句"）
"""
import os
import sys
import json
import collections

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import lhm_align_line as A
import lhm_align_sent as L


def main():
    print("加载 1998 韵句 ...", flush=True)
    verses = A.load_v98_verses(verbose=True)
    print("加载誊印列 ...", flush=True)
    cols = L.load_teng_cols()

    lv = np.array([len(v[1]) for v in verses])
    lc = np.array([len(c[0]) for c in cols])
    print("1998 韵句 %d 条，字数分布：%s" % (len(verses), cnt(lv)))
    print("誊印列   %d 列，字数分布：%s" % (len(cols), cnt(lc)))
    print("数量比 誊印列/韵句 = %.3f" % (len(cols) / len(verses)))
    print("总字数比 誊印/1998 = %.3f" % (lc.sum() / max(1, lv.sum())))

    # --- 长列举例 ---
    idx = np.where(lc >= 12)[0]
    print("\n长列(>=12字) %d 列，前 12 例：" % len(idx))
    for i in idx[:12]:
        c = cols[i]
        print("  [%s p%d c%d] %d字 %s" % (os.path.basename(str(c[1])), c[2], c[3],
                                     len(c[0]), c[0]))
    idx2 = np.where((lc >= 8) & (lc < 12))[0]
    print("\n中列(8~11字) %d 列，前 8 例：" % len(idx2))
    for i in idx2[:8]:
        c = cols[i]
        print("  [%s p%d c%d] %d字 %s" % (os.path.basename(str(c[1])), c[2], c[3],
                                     len(c[0]), c[0]))

    # --- 短列举例 ---
    idx3 = np.where(lc <= 5)[0]
    print("\n短列(<=5字) %d 列，前 10 例：" % len(idx3))
    for i in idx3[:10]:
        c = cols[i]
        print("  [%s p%d c%d] %d字 %s" % (os.path.basename(str(c[1])), c[2], c[3],
                                     len(c[0]), c[0]))

    # --- 逐页看一整页的列结构 ---
    print("\n===== 抽 3 页的完整列序列 =====")
    bypg = collections.OrderedDict()
    for c in cols:
        bypg.setdefault((c[1], c[2]), []).append(c)
    for k in list(bypg.keys())[:1] + list(bypg.keys())[500:501] + list(bypg.keys())[9000:9001]:
        g = bypg[k]
        print("\n-- %s p%d : %d 列 --" % (os.path.basename(str(k[0])), k[1], len(g)))
        for c in g:
            print("   c%-2d %2d字 %s" % (c[3], len(c[0]), c[0]))


def cnt(a):
    d = collections.Counter(a.tolist())
    return " ".join("%d字:%d" % (k, d[k]) for k in sorted(d))


if __name__ == "__main__":
    main()
