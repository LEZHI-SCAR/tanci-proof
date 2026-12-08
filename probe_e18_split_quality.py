# -*- coding: utf-8 -*-
"""**探针：串列段边界来源方案的全书口径段长分布对比（E-4h 配套）**

比较两种串列切分方案在**全书**（563,186 列审计表）上的断句质量：

  * **grid**（现状，默认）：7 格网格切分
  * **sv**（被否证）：步骤 F 的实际切点；`sv` 不完整（不覆盖整列）时回落到 grid

输出两种方案下的**全书**段长分布、7 字句占比、>7 字段占比、1~3 字碎句占比，
以及段总数 —— 这是「改用 sv 得不偿失」这条结论的**全书口径证据**。

★ 口径说明：审计表里 `nchar<=7` 的列是整列一句（R1），两种方案完全一致，
  不计入下面的串列对比；但它们的段数要计入全书总段数。
"""
import os
import re
import sys
import json
import time
import argparse
import collections

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
ALIGN = os.path.join(BASE, "work", "lhm_align_page", "line_map12mr.npz")
SPLIT = os.path.join(BASE, "work", "lhm_align_page", "split_map.npz")
BASE3 = os.path.join(BASE, "work", "lhm_teng_base3.json")


def grid_split(L):
    if L <= 7:
        return [(0, L)]
    segs, p0, rem = [], 0, L
    while rem > 0:
        t = min(7, rem)
        segs.append((p0, p0 + t))
        p0 += t
        rem -= t
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()

    from lhm_align_dp import load_rows

    d = json.load(open(BASE3, encoding="utf-8"))
    rows = load_rows(d["pages"])
    rowidx = {}
    for i, (h, pi, li) in enumerate(rows):
        rowidx[(pi, li)] = i

    seg_of_row = collections.defaultdict(list)
    sz = np.load(SPLIT)
    for k in range(len(sz["spl_ri"])):
        seg_of_row[int(sz["spl_ri"][k])].append(
            (int(sz["spl_off"][k][0]), int(sz["spl_off"][k][1]),
             int(sz["spl_v"][k])))
    for ri in seg_of_row:
        seg_of_row[ri].sort()

    n_col = 0
    n_r1 = 0                     # 整列一句
    n_serial = 0                 # 串列
    n_sv_used = 0                # sv 实际生效的列
    n_sv_fallback = 0            # sv 不完整 ⇒ 回落到 grid
    len_grid = collections.Counter()
    len_sv = collections.Counter()
    tot_grid = tot_sv = 0

    with open(a.audit, encoding="utf-8") as f:
        f.readline()
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 9:
                continue
            page, ln, L = int(p[1]), int(p[2]), int(p[4])
            n_col += 1
            if L <= 7:
                n_r1 += 1
                # ★ R1 = 整列一句 ⇒ 段长 = 列长 L（不是 1）
                len_grid[L] += 1
                len_sv[L] += 1
                tot_grid += 1
                tot_sv += 1
                continue
            n_serial += 1
            ri = rowidx.get((page, ln))
            sv = seg_of_row.get(ri) if ri is not None else None
            full = False
            if sv:
                full = (sv[0][0] == 0 and sv[-1][1] == L
                        and all(sv[i + 1][0] == sv[i][1]
                                for i in range(len(sv) - 1)))
            gs = grid_split(L)
            for (s0, s1) in gs:
                len_grid[s1 - s0] += 1
            tot_grid += len(gs)
            if full:
                n_sv_used += 1
                for (s0, s1, _v) in sv:
                    len_sv[s1 - s0] += 1
                tot_sv += len(sv)
            else:
                n_sv_fallback += 1
                for (s0, s1) in gs:
                    len_sv[s1 - s0] += 1
                tot_sv += len(gs)

    def pct(counter, total):
        return {k: round(100.0 * v / max(1, total), 3)
                for k, v in sorted(counter.items())}

    def quality(counter, total):
        sevens = counter.get(7, 0)
        over7 = sum(v for k, v in counter.items() if k > 7)
        tiny = sum(v for k, v in counter.items() if k <= 3)
        return {"总段数": total,
                "7字句%": round(100.0 * sevens / max(1, total), 2),
                ">7字段%": round(100.0 * over7 / max(1, total), 2),
                "1~3字碎句%": round(100.0 * tiny / max(1, total), 2)}

    qg = quality(len_grid, tot_grid)
    qs = quality(len_sv, tot_sv)
    print("\n──── 全书口径对比 ────")
    print("  审计列 %d   整列一句(R1) %d   串列 %d" % (n_col, n_r1, n_serial))
    print("  sv 实际生效列 %d   sv 不完整回落到 grid %d" % (n_sv_used, n_sv_fallback))
    print()
    print("  %-14s %14s %14s %10s" % ("指标", "grid(现状)", "sv(改法)", "变化"))
    for key in ("总段数", "7字句%", ">7字段%", "1~3字碎句%"):
        if key == "总段数":
            print("  %-14s %14d %14d %10d"
                  % (key, qg[key], qs[key], qs[key] - qg[key]))
        else:
            print("  %-14s %13.2f%% %13.2f%% %9.2f 点"
                  % (key, qg[key], qs[key], qs[key] - qg[key]))
    print()
    print("  grid 段长分布(%%)：%s" % pct(len_grid, tot_grid))
    print("  sv   段长分布(%%)：%s" % pct(len_sv, tot_sv))

    res = {"n_col": n_col, "n_r1": n_r1, "n_serial": n_serial,
           "n_sv_used": n_sv_used, "n_sv_fallback": n_sv_fallback,
           "grid": qg, "sv": qs,
           "len_grid": pct(len_grid, tot_grid), "len_sv": pct(len_sv, tot_sv)}
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print("\n-> %s" % a.out)
    print("耗时 %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
