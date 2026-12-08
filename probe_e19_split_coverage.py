# -*- coding: utf-8 -*-
"""**探针：两种串列切分方案下的底本标点覆盖净增（E-4h 配套，统一口径）**

════════════════════════════════════════════════════════════════════
★ 为什么需要这个探针
════════════════════════════════════════════════════════════════════
`probe_e16` 报的「底本标点覆盖 9.2% → 98.7%」是**口径错误**：
两个数字的分母根本不是同一批段（一个是现状总段数，一个是 sv 子集的段数）。
本探针用**同一批列、同一套规则、同一个分母**重算，得到可比的净增。

规则（两方案完全一致）：
  段能取到底本标点 ⇔ 该段有韵句号 v，且
    v 在「干净（非行末）」表 → 用干净标点
    elif v 在「含行末」表      → 用行末标点（第二级来源）
    else                      → 无底本标点，走模型兜底

韵句号来源：
  grid 方案：仅当 `len(sv) == len(网格段数)` 时才用 sv 的 v（★现状行为）
  sv   方案：直接用 sv 的 v（每个 sv 段一个 v），sv 不完整时回落 grid

分母：两方案各自的**全书总段数**（R1 整列一句 + 串列切分后的段）。
"""
import os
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

    from lhm_v98_marked import load_v98_verses_marked
    from lhm_align_dp import load_rows

    verses = load_v98_verses_marked(verbose=True)
    clean_punct, all_punct = set(), set()
    for vv, item in enumerate(verses):
        if item[2]:
            all_punct.add(vv)
            if not item[3]:
                clean_punct.add(vv)

    d = json.load(open(BASE3, encoding="utf-8"))
    rows = load_rows(d["pages"])
    rowidx = {}
    for i, (h, pi, li) in enumerate(rows):
        rowidx[(pi, li)] = i
    z = np.load(ALIGN)
    row2v = z["row2v"]

    seg_of_row = collections.defaultdict(list)
    sz = np.load(SPLIT)
    for k in range(len(sz["spl_ri"])):
        seg_of_row[int(sz["spl_ri"][k])].append(
            (int(sz["spl_off"][k][0]), int(sz["spl_off"][k][1]),
             int(sz["spl_v"][k])))
    for ri in seg_of_row:
        seg_of_row[ri].sort()

    # 两方案各自：总段数 / 干净命中 / 行末命中
    g_tot = g_clean = g_last = 0
    s_tot = s_clean = s_last = 0
    n_sv_used = n_sv_fb = 0
    over7_grid = over7_sv = 0

    with open(a.audit, encoding="utf-8") as f:
        f.readline()
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 9:
                continue
            page, ln, L = int(p[1]), int(p[2]), int(p[4])
            ri = rowidx.get((page, ln))
            sv = seg_of_row.get(ri) if ri is not None else None
            full = bool(sv) and (sv[0][0] == 0 and sv[-1][1] == L
                                 and all(sv[i + 1][0] == sv[i][1]
                                         for i in range(len(sv) - 1)))

            # ---------- grid 方案（现状）----------
            if L <= 7:
                g_tot += 1
                s_tot += 1          # ★ R1 整列一句：两方案完全一致
                # R1 = 整列一句 ⇒ 韵句号直接来自 row2v
                if ri is not None:
                    v = int(row2v[ri])
                    if v >= 0:
                        if v in clean_punct:
                            g_clean += 1
                            s_clean += 1
                        elif v in all_punct:
                            g_last += 1
                            s_last += 1
                continue
            gs = grid_split(L)
            g_tot += len(gs)
            if sv and len(sv) == len(gs):
                for (_s0, _s1, v) in sv:
                    if v in clean_punct:
                        g_clean += 1
                    elif v in all_punct:
                        g_last += 1

            # ---------- sv 方案 ----------
            if full:
                n_sv_used += 1
                s_tot += len(sv)
                for (_s0, _s1, v) in sv:
                    if v in clean_punct:
                        s_clean += 1
                    elif v in all_punct:
                        s_last += 1
                for (_s0, s1, _v) in sv:
                    if s1 - _s0 > 7:
                        over7_sv += 1
            else:
                n_sv_fb += 1
                s_tot += len(gs)
                if sv and len(sv) == len(gs):
                    for (_s0, _s1, v) in sv:
                        if v in clean_punct:
                            s_clean += 1
                        elif v in all_punct:
                            s_last += 1
                for (_s0, s1) in gs:
                    if s1 - _s0 > 7:
                        over7_grid += 1

    def rep(tot, cl, la):
        return {"总段数": tot, "底本直取合计": cl + la,
                "干净": cl, "行末": la,
                "底本直取%": round(100.0 * (cl + la) / max(1, tot), 2)}

    G, S = rep(g_tot, g_clean, g_last), rep(s_tot, s_clean, s_last)
    print("\n──── 统一口径对比（同一批列 / 同一套规则）────")
    print("  sv 实际生效列 %d   回落到 grid %d" % (n_sv_used, n_sv_fb))
    print()
    print("  %-16s %14s %14s %12s" % ("指标", "grid(现状)", "sv(改法)", "变化"))
    for key in ("总段数", "底本直取合计", "干净", "行末"):
        print("  %-16s %14d %14d %12d"
              % (key, G[key], S[key], S[key] - G[key]))
    print("  %-16s %13.2f%% %13.2f%% %10.2f 点"
          % ("底本直取%", G["底本直取%"], S["底本直取%"],
             S["底本直取%"] - G["底本直取%"]))
    print()
    print("  >7 字段：grid %d 段   sv %d 段" % (over7_grid, over7_sv))

    res = {"grid": G, "sv": S,
           "delta_pct": round(S["底本直取%"] - G["底本直取%"], 2),
           "n_sv_used": n_sv_used, "n_sv_fallback": n_sv_fb,
           "over7_grid": over7_grid, "over7_sv": over7_sv}
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print("\n-> %s" % a.out)
    print("耗时 %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
