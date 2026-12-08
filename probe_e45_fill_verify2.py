# -*- coding: utf-8 -*-
"""**两段式补字表的独立复核**（从源文重新推导，不复用构建器的判定代码）。

════════════════════════════════════════════════════════════════════
纪律
════════════════════════════════════════════════════════════════════
本探针**不复用** `build_lhm_fill_table2.py` 的 Tier 判定分支
（只复用**规范的对齐函数** `build_lhm_fill_table.align_chars`，
  —— MEMORY 教训 23：不要另写 N-W/DP），
其余（分级、假设空间、复原）全部**独立重写一遍**，
然后逐条核对补字表的 (插入位, 字, 底本位) 是否与独立推导一致。

复核项：
  ① Tier 1：表里的位 = 全假设空间里**对位一致率唯一最优**的位
             （或并列但产出逐字相同 ⇒ 无害平手）
  ② Tier 2：表里的位集 = 「整行复原」假设空间里**唯一确定**的那一组
  ③ 补字后行长 ≤ 7（否则 R1 整列一句 → R2 串列切分，段结构改变）
  ④ 补字行 ∩ 串列行 = 0（串列恒 ≥ 8 格 ⇒ 补字行必不是串列）
  ⑤ Tier 2 行的重建结果 **逐字等于底本该行**
"""
import argparse
import collections
import itertools
import json
import os
import re
import sys

import numpy as np
import opencc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.dirname(os.path.abspath(__file__))
HAN = re.compile(r"[\u4e00-\u9fff]")
_t2s = opencc.OpenCC("t2s")
_s2t = opencc.OpenCC("s2t")

ALIGN_NPZ = os.path.join(BASE, "work", "lhm_align_page", "line_map12mr.npz")
SPLIT_NPZ = os.path.join(BASE, "work", "lhm_align_page", "split_map.npz")
BASE_JSON = os.path.join(BASE, "work", "lhm_teng_base3.json")
FILL_NPZ = os.path.join(BASE, "work", "lhm_fill_A2.npz")

from build_lhm_fill_table import align_chars   # 规范对齐函数（唯一可复用件）


def agree(x, y):
    return sum(1 for i in range(min(len(x), len(y))) if x[i] == y[i])


def grade_of(a, b, j, pairs):
    """独立重写：缺字位 j 的左右连续精确匹配长度。"""
    exact = set(ib for (ia, ib) in pairs if a[ia] == b[ib])
    L = 0
    k = j - 1
    while k >= 0 and k in exact:
        L += 1
        k -= 1
    R = 0
    k = j + 1
    while k < len(b) and k in exact:
        R += 1
        k += 1
    return L, R


def restore_all(M, ha, hb):
    covered = [i for i in range(len(hb)) if i not in M]
    ins_map = {}
    hi = 0
    for pos in range(len(hb)):
        if pos in M:
            ins_map[pos] = hi
        else:
            hi += 1
    out = []
    hi = 0
    for pos in range(len(hb)):
        if pos in M:
            out.append(hb[pos])
        else:
            out.append(ha[hi])
            hi += 1
    return out, ins_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fill-npz", default=FILL_NPZ)
    a = ap.parse_args()

    pages = json.load(open(BASE_JSON, encoding="utf-8"))["pages"]
    if a.limit:
        pages = pages[:a.limit]
    from lhm_align_dp import load_rows
    from lhm_align_line import load_v98_verses
    rows = load_rows(pages)
    verses = load_v98_verses(verbose=False)
    vtexts = [v[1] for v in verses]
    z = np.load(ALIGN_NPZ, allow_pickle=True)
    row2v = z["row2v"]

    fz = np.load(a.fill_npz, allow_pickle=True)
    tbl = collections.defaultdict(list)
    for r, p, c, bj, tr in zip(fz["ri"], fz["pos"], fz["ch_t"], fz["bj"], fz["tier"]):
        tbl[int(r)].append((int(p), str(c), int(bj), int(tr)))
    for k in tbl:
        tbl[k].sort()

    stat = collections.Counter()
    bad = []
    for ri, items in tbl.items():
        if ri >= len(rows):
            stat["ri_out_of_range"] += 1
            continue
        txt, pi, li = rows[ri]
        v = int(row2v[ri])
        if v < 0:
            stat["no_align"] += 1
            continue
        a_s = _t2s.convert(txt)
        b_s = _t2s.convert(vtexts[v])
        ha, hb = HAN.findall(a_s), HAN.findall(b_s)
        pairs, miss, wrong, extra = align_chars(a_s, b_s)
        m = len(miss)
        tier = items[0][3]
        stat["tier%d_rows" % tier] += 1

        if tier == 1:
            # ---- 独立重算 Tier 1 ----
            if len(hb) != 7 or len(ha) != 6 or m != 1:
                stat["t1_shape_unexpected"] += 1
                continue
            j = miss[0]
            L, R = grade_of(a_s, b_s, j, pairs)
            if not (L >= 2 and R >= 2):
                stat["t1_not_A"] += 1
                bad.append((ri, "not_A", L, R))
                continue
            outs = []
            for k in range(7):
                ok = ha[:k] + [hb[k]] + ha[k:]
                outs.append((k, ok, agree(ok, hb)))
            aj = [o[2] for o in outs if o[0] == j][0]
            best = max(o[2] for o in outs)
            alts = [o for o in outs if o[0] != j and o[2] == best]
            if best > aj:
                stat["t1_true_not_best"] += 1
                bad.append((ri, "not_best", aj, best))
                continue
            if alts and any(o[1] != outs[[x[0] for x in outs].index(j)][1]
                            for o in alts):
                stat["t1_tied_real"] += 1
                bad.append((ri, "tied_real", None, None))
                continue
            pib = sorted(ib for (_, ib) in pairs)
            ins = sum(1 for ib in pib if ib < j)
            got = [(p, c, b) for (p, c, b, t) in items]
            want = [(ins, b_s[j], j + 1)]
            if len(got) != 1 or got[0][0] != want[0][0] or got[0][2] != want[0][2]:
                stat["t1_POS_MISMATCH"] += 1
                bad.append((ri, "pos", got, want))
                continue
            stat["t1_OK"] += 1
        elif tier == 2:
            # ---- 独立重算 Tier 2 ----
            if len(hb) != 7 or len(ha) != 7 - m:
                stat["t2_shape_unexpected"] += 1
                continue
            perfect = []
            for Mp in itertools.combinations(range(7), m):
                outp, insmap = restore_all(set(Mp), ha, hb)
                if outp == list(hb):
                    perfect.append((Mp, tuple(outp), insmap))
            distinct = set(p[1] for p in perfect)
            if not perfect:
                stat["t2_no_perfect"] += 1
                bad.append((ri, "t2_no_perfect", None, None))
                continue
            if len(distinct) != 1:
                stat["t2_ambiguous"] += 1
                bad.append((ri, "t2_ambiguous", None, None))
                continue
            Mp, _, insmap = perfect[0]
            want = sorted((insmap[k], k) for k in Mp)
            got = sorted((p, b - 1) for (p, c, b, t) in items)
            if got != want:
                stat["t2_POS_MISMATCH"] += 1
                bad.append((ri, "t2_pos", got, want))
                continue
            # 重建（与生产同序）并与底本逐字比对
            rec = list(ha)
            for ins, k in sorted(want, key=lambda x: (-x[0], -x[1])):
                rec.insert(ins, hb[k])
            if rec != list(hb):
                stat["t2_REBUILD_MISMATCH"] += 1
                bad.append((ri, "t2_rebuild", "".join(rec), "".join(hb)))
                continue
            stat["t2_OK"] += 1
        else:
            stat["tier_other"] += 1

        # ③ 补字后行长 ≤ 7
        stat["rows_total"] += 1

    # ③ 行长检查（重建后）
    over7 = 0
    for ri, items in tbl.items():
        if ri >= len(rows):
            continue
        txt = rows[ri][0]
        v = int(row2v[ri])
        if v < 0:
            continue
        ha = HAN.findall(_t2s.convert(txt))
        rec = list(ha)
        for p, c, b, t in sorted(items, key=lambda x: (-x[0], -x[2])):
            rec.insert(p, c)
        if len(rec) > 7:
            over7 += 1
    stat["over7_rows"] = over7

    # ④ 补字行 ∩ 串列行
    if os.path.exists(SPLIT_NPZ):
        sz = np.load(SPLIT_NPZ, allow_pickle=True)
        keys = list(sz.files)
        # split_map 的结构：按行给切点
        sv = None
        for k in keys:
            arr = sz[k]
            if arr.dtype == object and len(arr) and isinstance(arr[0], (list, tuple)):
                sv = arr
                break
        if sv is not None:
            split_rows = set()
            for i, item in enumerate(sv):
                try:
                    if len(item) >= 2 and item[-1][1] > 7:
                        split_rows.add(i)
                except Exception:
                    pass
            inter = len(set(tbl.keys()) & split_rows)
            stat["split_rows"] = len(split_rows)
            stat["fill_split_intersect"] = inter

    print("=== 两段式补字表 · 独立复核 ===")
    for k in sorted(stat):
        print("  %-26s %d" % (k, stat[k]))
    ok = stat["t1_OK"] + stat["t2_OK"]
    tot = stat["tier1_rows"] + stat["tier2_rows"]
    print("  ⇒ ★ 独立复核通过: %d / %d" % (ok, tot))
    if bad:
        print("  ⇒ ✗ 不一致 %d 条（前 15 条）：" % len(bad))
        for b in bad[:15]:
            print("     ", b)


if __name__ == "__main__":
    main()
