# -*- coding: utf-8 -*-
"""**校记异文抽样** —— 人工判读用。

目的
----
当前校记 828,601 条字差 / ~80 万条目，几乎等于 **OCR 讹字率**，
不是版本异文率。必须先人工抽样判读，才能校准「异文准入闸」。

抽样条件（可调）：
  * 对齐可信：行相似度 ≥ conf
  * 差异**孤立**：差异位前后各有 ≥1 字精确匹配（NW 对齐的 match 上下文）
  * 差异为**单字替换**

输出每条：誊印行 / 1998 韵句 / 差异字对 / 前后各 2 字上下文
供人工判断：是 **OCR 讹字**（应过滤）还是 **真异文**（应入校记）。

跑法（环境 A）：
  D:/Python/Python314/python.exe diag_lhm_yiwen.py --n 60
"""
import os
import re
import sys
import json
import random
import argparse

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_dp import load_rows
from lhm_align_line import load_v98_verses
from lhm_align_row7 import T2S

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
HAN = re.compile(r"[\u3400-\u9fff]")


def nw(a, b):
    """Needleman-Wunsch（匹配+1 / 不匹配-1 / 空位-1），返回配对表。"""
    n, m = len(a), len(b)
    F = np.zeros((n + 1, m + 1), dtype=np.int32)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            F[i, j] = max(F[i - 1, j - 1] + (1 if a[i - 1] == b[j - 1] else -1),
                          F[i - 1, j] - 1, F[i, j - 1] - 1)
    i, j = n, m
    pairs = []
    while i > 0 and j > 0:
        if F[i, j] == F[i - 1, j - 1] + (1 if a[i - 1] == b[j - 1] else -1):
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif F[i, j] == F[i - 1, j] - 1:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base3.json"))
    ap.add_argument("--align", default=os.path.join(BASE, "work", "lhm_align_page",
                                                    "line_map12mr.npz"))
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--conf", type=float, default=0.80)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=os.path.join(BASE, "logs", "lhm_yiwen_sample.txt"))
    a = ap.parse_args()

    verses = load_v98_verses(verbose=False)
    vtexts = [T2S.convert(v[1]) for v in verses]
    vhan = ["".join(HAN.findall(t)) for t in vtexts]

    d = json.load(open(a.base, encoding="utf-8"))
    rows = load_rows(d["pages"])
    raw = [r[0] for r in rows]
    rhan = ["".join(HAN.findall(T2S.convert(r[0]))) for r in rows]

    z = np.load(a.align)
    r2v = z["row2v"]
    conf = z["vconf"]

    cand = []
    for ri in range(len(rows)):
        v = int(r2v[ri])
        if v < 0 or float(conf[ri]) < a.conf:
            continue
        if not rhan[ri] or len(rhan[ri]) > 7:
            continue
        cand.append((ri, v))

    random.seed(a.seed)
    random.shuffle(cand)
    print("候选对齐对（conf≥%.2f 且行长≤7）：%d" % (a.conf, len(cand)))

    out = []
    shown = 0
    for ri, v in cand:
        if shown >= a.n:
            break
        A, B = rhan[ri], vhan[v]
        pr = nw(A, B)
        diff = [(ia, ib) for ia, ib in pr if A[ia] != B[ib]]
        if len(diff) != 1:
            continue
        ia, ib = diff[0]
        # 孤立性：差异位前后各 1 字精确匹配
        before = [x for x in pr if x[1] < ib and x[0] < ia]
        after = [x for x in pr if x[1] > ib and x[0] > ia]
        ok = any(A[x[0]] == B[x[1]] for x in before[-1:]) or ib == 0
        ok2 = any(A[x[0]] == B[x[1]] for x in after[:1]) or ib == len(B) - 1
        if not (ok and ok2):
            continue
        out.append((ri, v, A, B, A[ia], B[ib], ia, ib))
        shown += 1

    lines = []
    lines.append("=== 异文抽样（人工判读用）conf≥%.2f，单字替换且上下文匹配 ===" % a.conf)
    for ri, v, A, B, ca, cb, ia, ib in out:
        lines.append("V%-7d 誊印=%s  正文=%s  差[%d]「%s」→「%s」  上文「%s」 下文「%s」"
                     % (v, A, B, ib, ca, cb,
                        B[max(0, ib - 2):ib], B[ib + 1:ib + 3]))
        lines.append("        誊印原样：%s" % raw[ri])
    txt = "\n".join(lines)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(txt)
    print("\n".join(lines))
    print("\n-> %s" % a.out)


if __name__ == "__main__":
    main()
