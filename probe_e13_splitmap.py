# -*- coding: utf-8 -*-
"""**探针：串列的段边界该用「7 格网格」还是「对齐表的实际切分」？**

════════════════════════════════════════════════════════════════════
背景
════════════════════════════════════════════════════════════════════
`build_lhm_teng3.py` 处理「>7 格的列（串列）」时：
  * **段边界**：自己按 7 格网格切（`split_long_by_grid`）
  * **韵句号**：`split_map.npz` 的段（**只在 `len(sv) == len(segs)` 时才用**）

⇒ 若网格切的段数 ≠ 对齐表的实际段数 ⇒ `vlist = None`
⇒ **整列串列的所有段都拿不到底本标点** ⇒ 内部切点一律落「，」
⇒ 全书实测 `grid` 段一致率仅 **1.15%**（6,360 段，陷阱 68）。

本脚本实测：
  ① 串列（nseg>1）里，能命中 `len(sv)==len(segs)` 的比例有多少；
  ② 若改用**对齐表的实际段边界**（`sv` 的 off），段数会变成多少；
  ③ 改用实际段边界后，每段的韵句号能否查到**非行末**的干净底本标点
     ⇒ 能查到 ⇒ `grid` 错误自然消失，段类型由底本决定；
  ④ 查不到的段还剩多少（需要模型兜底）。
"""
import os
import re
import sys
import json
import time
import collections

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
ALIGN = os.path.join(BASE, "work", "lhm_align_page", "line_map12mr.npz")
SPLIT = os.path.join(BASE, "work", "lhm_align_page", "split_map.npz")
BASE3 = os.path.join(BASE, "work", "lhm_teng_base3.json")
AUDIT = os.path.join(BASE, "work", "teng3_full_audit.tsv")
OUT = os.path.join(BASE, "logs", "e13_splitmap_probe.json")

VERSE_LEN = 7


def split_long_by_grid(n, step=VERSE_LEN):
    """与 build_lhm_teng3.py 相同的网格切法（复制以免依赖导入）。"""
    segs = []
    rem = n
    while rem > 0:
        take = min(step, rem)
        segs.append(take)
        rem -= take
    return segs


def main():
    t0 = time.time()
    from lhm_v98_marked import load_v98_verses_marked
    from lhm_align_dp import load_rows

    print("载入 1998 韵句（带标记）...", flush=True)
    verses = load_v98_verses_marked(verbose=True)

    # 干净底本标点（非行末）与全部文件内标点（含行末）
    clean_punct = {}
    all_punct = {}
    is_last_cnt = 0
    for vv, item in enumerate(verses):
        pf = item[2]
        if pf:
            all_punct[vv] = pf
            if not item[3]:
                clean_punct[vv] = pf
            else:
                is_last_cnt += 1
    print("  干净（非行末）%d / 含行末 %d"
          % (len(clean_punct), len(all_punct)), flush=True)

    d = json.load(open(BASE3, encoding="utf-8"))
    rows = load_rows(d["pages"])
    rowidx = {}
    for i, (h, pi, li) in enumerate(rows):
        rowidx[(pi, li)] = i

    z = np.load(ALIGN)
    row2v = z["row2v"]
    rowmeta = z["rowmeta"]

    sz = np.load(SPLIT)
    seg_verses = collections.defaultdict(list)
    for k in range(len(sz["spl_ri"])):
        ri = int(sz["spl_ri"][k])
        seg_verses[ri].append((int(sz["spl_off"][k][0]), int(sz["spl_off"][k][1]),
                                int(sz["spl_v"][k])))
    for ri in seg_verses:
        seg_verses[ri].sort()
    print("  split_map 覆盖 %d 行" % len(seg_verses), flush=True)

    # ---- 扫审计表 ----
    stat = collections.Counter()
    n_grid_col = 0
    n_hit_same = 0            # 段数一致 ⇒ 现在已在用对齐表段号
    n_use_split = 0           # 可以改用对齐表实际段边界
    n_split_only = 0          # 对齐表有段、但段数与网格不同 ⇒ 现在被丢弃
    seg_now = 0              # 现状：网格段数
    seg_new = 0              # 改用实际段边界后的段数
    clean_hit = 0            # 改用实际段边界后，能查到干净底本标点的段数
    all_hit = 0              # 能查到（含行末）底本标点的段数
    no_verse = 0             # 拿不到韵句号的段
    detail = []

    with open(AUDIT, encoding="utf-8") as f:
        f.readline()
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 9:
                continue
            page, ln, nseg = int(p[1]), int(p[2]), int(p[5])
            if nseg <= 1:
                continue
            n_grid_col += 1
            ri = rowidx.get((page, ln))
            if ri is None:
                stat["no_row"] += 1
                continue
            sv = seg_verses.get(ri)
            seg_now += nseg
            if not sv:
                stat["no_sv"] += 1
                seg_new += nseg
                continue
            if len(sv) == nseg:
                n_hit_same += 1
            else:
                n_split_only += 1
                if len(detail) < 20:
                    detail.append({"ri": ri, "grid_segs": nseg,
                                   "split_segs": len(sv),
                                   "split_off": [[int(a), int(b)] for a, b, _ in sv],
                                   "split_v": [int(v) for _, _, v in sv]})
            # 改用「对齐表实际段边界」
            seg_new += len(sv)
            for _, _, vv in sv:
                if vv in clean_punct:
                    clean_hit += 1
                elif vv in all_punct:
                    all_hit += 1
                else:
                    no_verse += 1

    n_seg_total = seg_now
    print("\n──── 结果 ────")
    print("  串列（nseg>1）列数：%d" % n_grid_col)
    print("  现状网格段总数：%d" % seg_now)
    print("  ★ 段数与对齐表一致（现状已在用对齐表段号）：%d 列（%.1f%%）"
          % (n_hit_same, 100.0 * n_hit_same / max(1, n_grid_col)))
    print("  ★ 对齐表有段、但段数≠网格段数（现状被丢弃）：%d 列（%.1f%%）"
          % (n_split_only, 100.0 * n_split_only / max(1, n_grid_col)))
    print("  改用对齐表实际段边界后的段总数：%d" % seg_new)
    print("  ★ 其中能查到【非行末】干净底本标点：%d（%.1f%%）"
          % (clean_hit, 100.0 * clean_hit / max(1, seg_new)))
    print("  ★ 能查到【含行末】底本标点：%d（%.1f%%）"
          % (all_hit, 100.0 * all_hit / max(1, seg_new)))
    print("  拿不到任何底本标点（需模型兜底）：%d（%.1f%%）"
          % (no_verse, 100.0 * no_verse / max(1, seg_new)))
    if detail:
        print("\n  样例（段数不一致）：")
        for d0 in detail[:8]:
            print("    ri=%d 网格%d段 vs 对齐表%d段 off=%s v=%s"
                  % (d0["ri"], d0["grid_segs"], d0["split_segs"],
                     d0["split_off"], d0["split_v"]))

    res = {"grid_cols": n_grid_col, "seg_now": seg_now, "seg_new": seg_new,
           "hit_same": n_hit_same, "split_only": n_split_only,
           "clean_hit": clean_hit, "all_hit": all_hit, "no_verse": no_verse,
           "detail": detail}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("\n-> %s  耗时 %.0fs" % (OUT, time.time() - t0))


if __name__ == "__main__":
    main()
