# -*- coding: utf-8 -*-
"""誊印本 -> 晋江版 的标点迁移质量实测。

判据（三个都要报）：
  1. 段内对齐一致率 match/(match+sub)  —— 对齐本身准不准
  2. 标签迁移率  migrated / (B 有效标点机会数)
  3. 抽样人工核对：迁移到 B 的标点位置是否合理
"""
import os
import re
import sys
import time
import json
import glob
import random

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

try:
    import opencc
    CC = opencc.OpenCC("s2t")
except Exception:
    CC = None

import migrate_punct as MP
import numpy as np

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
    jj = MP.jj_segments()
    a_txt = "".join(x[1] for x in jj)
    a_lab = np.concatenate([x[2] for x in jj])
    print("A(晋江版) %d 字，标点 %d" % (len(a_txt), int((a_lab > 0).sum())))

    p = zg_files()[0]
    pages = zg_pages(p)
    b_txt = "".join(t for _, t in pages)
    print("B(誊印本第一册) %d 字" % len(b_txt))

    K, window, max_seg = 3, 200, 400
    idx = MP.KGramIndex(a_txt, K)
    anchors = MP.anchor_chain(a_txt, b_txt, idx, K, window=window)
    print("锚点 %d" % len(anchors))

    y = np.full(len(b_txt), -100, dtype=np.int64)
    n_match = n_sub = 0
    n_seg = 0
    seg_qual = []
    for k in range(len(anchors) - 1):
        b0, a0 = anchors[k]
        b1, a1 = anchors[k + 1]
        if b1 - b0 < 2 or a1 - a0 < 2:
            continue
        if b1 - b0 > max_seg or a1 - a0 > max_seg:
            continue
        ops = MP.align_segment(a_txt[a0:a1], b_txt[b0:b1])
        if not ops:
            continue
        n_seg += 1
        m = sum(1 for _, _, op in ops if op == "m")
        s = sum(1 for _, _, op in ops if op == "s")
        n_match += m
        n_sub += s
        seg_qual.append(m / max(1, m + s))
        for ai, bj, op in ops:
            if op != "m":
                continue
            lab = a_lab[a0 + ai]
            if lab > 0:
                y[b0 + bj] = lab

    tot = n_match + n_sub
    print("\n段数 %d" % n_seg)
    print("对齐一致率 match/(match+sub) = %d/%d = %.4f"
          % (n_match, tot, n_match / max(1, tot)))
    seg_qual.sort()
    print("分段一致率 中位 %.4f  10%%分位 %.4f" %
          (seg_qual[len(seg_qual) // 2], seg_qual[len(seg_qual) // 10]))
    print("迁移到 B 的标点 %d 处" % int((y > 0).sum()))
    # B 侧应有的标点数（按 A 侧同段比例估计）
    print("B 有效率 %.4f" % (float((y >= 0).mean())))

    # ---- 抽样人工核对 ----
    pos = np.where(y > 0)[0]
    random.seed(7)
    print("\n抽样 8 处迁移结果：")
    for i in random.sample(list(pos), min(8, len(pos))):
        L = MP.LABELS[y[i]]
        print("  ...%s[%s]%s..." % (b_txt[max(0, i - 12):i + 1], L, b_txt[i + 1:i + 10]))


if __name__ == "__main__":
    main()
