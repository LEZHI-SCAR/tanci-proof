# -*- coding: utf-8 -*-
"""誊印本锚链可行性实验：不同 K / window 下，锚链的覆盖率与分段长度分布。

目标：找到一组参数，使 誊印本(繁体 OCR) 能稳定锚到 晋江版(简体人工标点)，
从而把 168 万字人工标点迁移到「繁体 + OCR 噪声」的真实输入形态上。
"""
import os
import re
import sys
import json
import glob
import time
import collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

try:
    import opencc
    CC = opencc.OpenCC("s2t")
except Exception:
    CC = None

import migrate_punct as MP

NEWBOOK = r"D:\文稿夹\新书"


def han(s):
    return "".join(c for c in s if "一" <= c <= "鿿")


def s2t(s):
    return CC.convert(s) if CC else s


def zg_files():
    d = os.path.join(NEWBOOK, "榴花梦-李桂玉", "誊印全本")
    fs = [p for p in glob.glob(os.path.join(d, "*.txt"))
          if "附册" not in os.path.basename(p)]
    return sorted(fs, key=MP._num)


def zg_pages(p):
    raw = MP.read(p)
    segs = re.split(r"=+\s*第\s*\d+\s*页\s*=+", raw)
    out = []
    for i, s in enumerate(segs):
        ls = [ln for ln in s.split("\n") if MP.RE_HAN.search(ln)]
        if not ls:
            continue
        out.append((i, han(s2t("".join(ls)))))
    return out


def main():
    t0 = time.time()
    jj = MP.jj_segments()
    a_txt = "".join(x[1] for x in jj)
    a_lab = []
    for x in jj:
        a_lab.extend(x[2].tolist())
    print("A(晋江版) %d 字，标点 %d" % (len(a_txt), sum(1 for x in a_lab if x > 0)))
    print("  注意：a_txt 含 '\\n' 作为 token，han() 会剔除 —— 检查一下")

    p = zg_files()[0]
    pages = zg_pages(p)
    b_txt = "".join(t for _, t in pages)
    print("B(誊印本第一册) %d 字 / %d 页" % (len(b_txt), len(pages)))

    for K in (2, 3, 4):
        idx = MP.KGramIndex(a_txt, K)
        for window in (200, 500, 2000):
            t1 = time.time()
            anchors = MP.anchor_chain(a_txt, b_txt, idx, K, window=window)
            # 覆盖率 = 被锚链区间覆盖的 B 字符比例
            cov = 0
            for k in range(len(anchors) - 1):
                b0, a0 = anchors[k]
                b1, a1 = anchors[k + 1]
                if 0 < b1 - b0 <= 400 and 0 < a1 - a0 <= 400:
                    cov += b1 - b0
            seglen = [anchors[k + 1][0] - anchors[k][0]
                      for k in range(len(anchors) - 1)]
            med = sorted(seglen)[len(seglen) // 2] if seglen else 0
            print("  K=%d window=%-5d 锚点 %6d  可用段 %6d  覆盖 %6d 字 (%.1f%%)  段长中位 %3d"
                  % (K, window, len(anchors), sum(1 for s in seglen if 0 < s <= 400),
                     cov, 100.0 * cov / len(b_txt), med))
    print("耗时 %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
