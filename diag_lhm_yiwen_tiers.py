# -*- coding: utf-8 -*-
"""**校记异文分档统计** —— 为「证据强度分层」校准闸门。

对全部已对齐对做字符级比对（Needleman-Wunsch），统计：
  * 完全一致的对（0 字差）
  * 单字替换的对：再按「差异前后各 k 字精确匹配」的锚定强度分层
  * 多字差异的对
  * 残字（誊印多出）按连续长度分层

跑法（环境 A）：
  D:/Python/Python314/python.exe diag_lhm_yiwen_tiers.py
"""
import os
import re
import sys
import json
import collections

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_dp import load_rows
from lhm_align_line import load_v98_verses
from lhm_align_row7 import T2S
from lhm_make_product5 import align_chars, head_ok

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
HAN = re.compile(r"[\u3400-\u9fff]")


def ctx(pairs, a, b, k):
    """差异位前后各 k 字精确匹配的连续长度。"""
    diff_idx = [i for i, (ia, ib) in enumerate(pairs) if a[ia] != b[ib]]
    if len(diff_idx) != 1:
        return None
    i = diff_idx[0]
    pre = 0
    j = i - 1
    while j >= 0 and pre < k:
        ia, ib = pairs[j]
        if ia != pairs[j + 1][0] - 1 or ib != pairs[j + 1][1] - 1:
            break
        if a[ia] != b[ib]:
            break
        pre += 1
        j -= 1
    suf = 0
    j = i + 1
    while j < len(pairs) and suf < k:
        ia, ib = pairs[j]
        if ia != pairs[j - 1][0] + 1 or ib != pairs[j - 1][1] + 1:
            break
        if a[ia] != b[ib]:
            break
        suf += 1
        j += 1
    return pre, suf


def main():
    verses = load_v98_verses(verbose=False)
    vtexts = [T2S.convert(v[1]) for v in verses]
    vhan = ["".join(HAN.findall(t)) for t in vtexts]

    d = json.load(open(os.path.join(BASE, "work", "lhm_teng_base3.json"), encoding="utf-8"))
    rows = load_rows(d["pages"])
    rhan = ["".join(HAN.findall(T2S.convert(r[0]))) for r in rows]

    z = np.load(os.path.join(BASE, "work", "lhm_align_page", "line_map12mr.npz"))
    r2v = z["row2v"]
    conf = z["vconf"]

    tiers = collections.Counter()
    extra_len = collections.Counter()
    n = 0
    for ri in range(len(rows)):
        v = int(r2v[ri])
        if v < 0:
            continue
        n += 1
        A, B = rhan[ri], vhan[v]
        pairs, miss, wrong, extra = align_chars(A, B)
        c = float(conf[ri])
        hk = head_ok(A, B)
        if not wrong and not extra:
            tiers["完全一致"] += 1
            continue
        if len(wrong) == 1:
            cxx = ctx(pairs, A, B, 9)
            if cxx is None:
                tiers["单字差（无法定位）"] += 1
            else:
                pre, suf = cxx
                strong = (pre >= 2 and suf >= 2)
                mid = (pre >= 1 and suf >= 1)
                key = "单字差-强锚定(前后各≥2字精确)" if strong else (
                    "单字差-中锚定(前后各≥1字精确)" if mid else "单字差-弱锚定")
                if c >= 0.85 and hk:
                    tiers[key + "/conf≥0.85+首字合"] += 1
                else:
                    tiers[key + "/未达闸"] += 1
        elif len(wrong) >= 2:
            tiers["多字差(≥2字)"] += 1
        for ia in extra:
            extra_len["残字"] += 1
    print("已对齐对：%d" % n)
    print("\n【异文分档】")
    for k, v in sorted(tiers.items(), key=lambda x: -x[1]):
        print("   %-42s %8d  %5.1f%%" % (k, v, 100.0 * v / n))
    print("\n【残字】共 %d 字" % extra_len["残字"])


if __name__ == "__main__":
    main()
