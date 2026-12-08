# -*- coding: utf-8 -*-
"""**探针：串列段边界改用「对齐表实际切点」的收益评估（E-4h）**

════════════════════════════════════════════════════════════════════
背景
════════════════════════════════════════════════════════════════════
`build_lhm_teng3.py` 处理「>7 格的列（串列）」时：
  * **段边界**：自己按 7 格网格切（`split_long_by_grid`）
  * **韵句号**：`split_map.npz` 的段（**只在 `len(sv) == len(segs)` 时才用**）

而 `seg_verses[ri]` 的 off 就是**列内**偏移（`ri` 是**列级**行号，
`rowidx[(pi, li)]` 里 li = 页内列下标）⇒ **可以直接拿来切列**，无需换算。

════════════════════════════════════════════════════════════════════
本脚本实测五个问题（决定「改不改」）
════════════════════════════════════════════════════════════════════
① 有多少列存在 `sv`（对齐表的实际切分），且 off **完整覆盖整列**？
② 现状（7 格网格）在这些列上能取到底本标点的比例是多少？
③ 改用 `sv` 切点后能取到底本标点的比例是多少？⇒ **注意口径**：
   现状在 `len(sv)==len(segs)` 时**已经在用** sv 的韵句号，
   所以「9.2% → 98.7%」是**口径错误**，真实净增要另行折算。
④ ★ **切分质量独立校验**：每段文本 vs 对应韵句文本的 LCS 相似度
   ——「按内容反推的切点」若真的准，相似度应接近 1；
   并与「7 格网格切点」在同一批列上做对照。
⑤ ★ **退一步的折中方案**：不动切点，只在**段数不匹配**时，
   给「能唯一对应」的网格段分配 sv 的韵句号 ⇒ 能补多少底本标点？

════════════════════════════════════════════════════════════════════
★ 半开区间陷阱
════════════════════════════════════════════════════════════════════
`spl_off` 是**半开区间** `[start, end)`（实测：nchar=13 时
`[(0,7),(7,13)]` 恰好覆盖 13 格）⇒ 判「完整覆盖」必须用
`sv[0][0]==0 and sv[-1][1]==L and all(sv[i+1][0]==sv[i][1])`，
**不能**按闭区间读（否则会误判成「一列都不完整」）。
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
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")

# 全书 v3 成品的底本直取段数（E-4g 全书重跑实测）
V3_TOTAL_SEG = 607053
V3_BOTTOM_SEG = 533319


def lcs_len(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0] * (len(b) + 1)
        for j, cb in enumerate(b, 1):
            if ca == cb:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = cur[j - 1] if cur[j - 1] >= prev[j] else prev[j]
        prev = cur
    return prev[-1]


def sim(a, b):
    if not a or not b:
        return 0.0
    return lcs_len(a, b) / float(min(len(a), len(b)))


def median(vals):
    if not vals:
        return 0.0
    s = sorted(vals)
    return s[len(s) // 2]


def grid_split(L):
    """7 格网格切分（现状），返回半开区间 list。"""
    if L <= 7:
        return [(0, L)]
    segs = []
    p0 = 0
    rem = L
    while rem > 0:
        t = min(7, rem)
        segs.append((p0, p0 + t))
        p0 += t
        rem -= t
    return segs


def sv_full(sv, L):
    """sv 的 off 是否半开区间连续覆盖整列。"""
    return (sv[0][0] == 0 and sv[-1][1] == L
            and all(sv[i + 1][0] == sv[i][1] for i in range(len(sv) - 1)))


def unique_container(sv, g0, g1):
    """网格段 [g0,g1) 是否**恰好等于**某个 sv 段。
    若是，返回该 sv 段的韵句号 v；否则返回 None。

    ★ 判据必须是「区间完全相等」，不能是「被包含」：
      「被包含」会把同一个 sv 段同时赋给多个网格段
      （实测 L=15：sv=[(0,3),(3,15)]，网格 (7,14) 与 (14,15) 都被 (3,15) 包含
        ⇒ 两个网格段都拿到 v=3010 ⇒ **一个韵句号被重复占用**
        ⇒ 破坏「V 号唯一」这个硬约束，且 (7,14) 其实只是 12 字段韵句的一部分）。
      只有区间完全相等才是真正的一对一对应。
    """
    for (s0, s1, v) in sv:
        if s0 == g0 and s1 == g1:
            return v
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()

    from lhm_v98_marked import load_v98_verses_marked
    from lhm_align_dp import load_rows

    verses = load_v98_verses_marked(verbose=True)
    clean_punct, all_punct = {}, {}
    for vv, item in enumerate(verses):
        pf = item[2]
        if pf:
            all_punct[vv] = pf
            if not item[3]:
                clean_punct[vv] = pf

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

    rows_audit = []
    with open(a.audit, encoding="utf-8") as f:
        f.readline()
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 9:
                continue
            rows_audit.append({"page": int(p[1]), "line": int(p[2]),
                               "nchar": int(p[4]), "nseg": int(p[5]),
                               "text": p[8]})
            if a.limit and len(rows_audit) >= a.limit:
                break
    print("  审计表 %d 列" % len(rows_audit), flush=True)

    stat = collections.Counter()
    cov_now_clean = cov_now_last = 0
    cov_sv_clean = cov_sv_last = 0
    seg_now_total = seg_sv_total = 0
    sim_sv, sim_grid = [], []
    seglen_sv = collections.Counter()
    seglen_grid = collections.Counter()
    n_sv_full = 0
    examples = []

    # ---- ⑤ 唯一对应折中方案的计数 ----
    n_mismatch_cols = 0            # 有 sv 且段数不匹配的列
    n_uniq_grids = 0              # 其中「能唯一对应」的网格段数
    n_uniq_with_punct = 0         # 其中能取到底本标点的段数
    uniq_examples = []

    for r in rows_audit:
        ri = rowidx.get((r["page"], r["line"]))
        if ri is None:
            continue
        L = r["nchar"]
        sv = seg_of_row.get(ri)
        grid_segs = grid_split(L)

        # ---- 现状：7 格网格 ----
        if sv and len(sv) == len(grid_segs):
            vlist_now = [v for (_, _, v) in sv]
        else:
            vlist_now = None
        seg_now_total += len(grid_segs)
        if vlist_now:
            for v in vlist_now:
                if v in clean_punct:
                    cov_now_clean += 1
                elif v in all_punct:
                    cov_now_last += 1

        if not sv:
            continue
        if not sv_full(sv, L):
            stat["sv_not_full"] += 1
            continue
        n_sv_full += 1
        seg_sv_total += len(sv)
        vlist_sv = [v for (_, _, v) in sv]
        for v in vlist_sv:
            if v in clean_punct:
                cov_sv_clean += 1
            elif v in all_punct:
                cov_sv_last += 1

        # ---- ⑤ 段数不匹配 ⇒ 能否唯一对应 ----
        if len(sv) != len(grid_segs):
            n_mismatch_cols += 1
            got = []
            used_v = set()
            for (g0, g1) in grid_segs:
                v = unique_container(sv, g0, g1)
                if v is None or v in used_v:
                    continue
                used_v.add(v)
                n_uniq_grids += 1
                got.append((g0, g1, v))
                if v in clean_punct or v in all_punct:
                    n_uniq_with_punct += 1
            if got and len(uniq_examples) < 10:
                uniq_examples.append({"L": L, "grid": len(grid_segs),
                                       "sv": len(sv),
                                       "sv_off": [[x, y] for x, y, _ in sv],
                                       "sv_v": [v for _, _, v in sv],
                                       "uniq": got})

        # ---- 切分质量独立校验 ----
        txt = "".join(HAN.findall(r["text"]))
        for si, (s0, s1, v) in enumerate(sv):
            seg_txt = txt[s0:s1]
            if not seg_txt:
                continue
            ref = "".join(HAN.findall(verses[v][1]))
            if not ref:
                continue
            seglen_sv[len(HAN.findall(seg_txt))] += 1
            sim_sv.append(sim(seg_txt, ref))
        if vlist_now:
            for si, (s0, s1) in enumerate(grid_segs):
                seg_txt = txt[s0:s1]
                if not seg_txt:
                    continue
                v = vlist_now[si]
                ref = "".join(HAN.findall(verses[v][1]))
                if not ref:
                    continue
                seglen_grid[len(HAN.findall(seg_txt))] += 1
                sim_grid.append(sim(seg_txt, ref))
        if len(examples) < 10 and len(sv) != len(grid_segs):
            examples.append({"L": L, "grid": len(grid_segs), "sv": len(sv),
                             "sv_off": [[x, y] for x, y, _ in sv],
                             "sv_v": [v for _, _, v in sv]})

    print("\n──── 结果 ────")
    print("  审计列 %d   其中串列（>7 格）对照集 %d"
          % (len(rows_audit), n_sv_full + stat["sv_not_full"]))
    print("  ★ 有 sv 且 off **完整覆盖整列**的列：%d（占串列 %.1f%%）"
          % (n_sv_full, 100.0 * n_sv_full /
             max(1, n_sv_full + stat["sv_not_full"])))
    print("  ★ sv 不完整（首尾不接或未覆盖整列）：%d" % stat["sv_not_full"])
    print()
    print("  --- 段数 ---")
    print("    现状（7 格网格）总段数：%d" % seg_now_total)
    print("    改法（sv 实际切点）总段数：%d" % seg_sv_total)
    print()
    print("  --- 底本标点覆盖（★ 口径见下方说明）---")
    tot_now = cov_now_clean + cov_now_last
    tot_sv = cov_sv_clean + cov_sv_last
    print("    现状可取底本标点：%d / %d = %.1f%%（干净 %d / 行末 %d）"
          % (tot_now, seg_now_total, 100.0 * tot_now / max(1, seg_now_total),
             cov_now_clean, cov_now_last))
    print("    改法可取底本标点：%d / %d = %.1f%%（干净 %d / 行末 %d）"
          % (tot_sv, seg_sv_total, 100.0 * tot_sv / max(1, seg_sv_total),
             cov_sv_clean, cov_sv_last))
    print()
    print("  --- ★ 切分质量独立校验（段文本 vs 对应韵句 LCS 相似度中位）---")
    print("    sv 实际切点：%d 段，中位 %.4f" % (len(sim_sv), median(sim_sv)))
    print("    7 格网格切：%d 段，中位 %.4f" % (len(sim_grid), median(sim_grid)))
    print("    sv 段长分布：%s" % dict(sorted(seglen_sv.items())))
    print("    网格段长分布：%s" % dict(sorted(seglen_grid.items())))

    print()
    print("  --- ⑤ 唯一对应折中方案（不动切点，只补韵句号）---")
    print("    sv 可用列 %d，其中段数不匹配 %d 列" % (n_sv_full, n_mismatch_cols))
    print("    ★ 唯一对应的网格段：%d 段，其中能取到底本标点：%d"
          % (n_uniq_grids, n_uniq_with_punct))
    now_pct = 100.0 * V3_BOTTOM_SEG / V3_TOTAL_SEG
    add_pct = 100.0 * n_uniq_with_punct / V3_TOTAL_SEG
    print("    现生产版底本直取 %d / %d = %.2f%%"
          % (V3_BOTTOM_SEG, V3_TOTAL_SEG, now_pct))
    print("    ★ 加『唯一对应』后预计：%d / %d = %.2f%%（+%.2f 点）"
          % (V3_BOTTOM_SEG + n_uniq_with_punct, V3_TOTAL_SEG,
             now_pct + add_pct, add_pct))
    if uniq_examples:
        print("    唯一对应样例：")
        for e in uniq_examples[:4]:
            print("      L=%d 网格%d段 vs sv%d段 uniq=%s"
                  % (e["L"], e["grid"], e["sv"], e["uniq"]))

    if examples:
        print("\n  段数不一致的样例：")
        for e in examples[:6]:
            print("    L=%d 网格%d段 vs sv%d段 off=%s v=%s"
                  % (e["L"], e["grid"], e["sv"], e["sv_off"], e["sv_v"]))

    res = {"n_audit": len(rows_audit), "sv_full": n_sv_full,
           "sv_not_full": stat["sv_not_full"],
           "seg_now_total": seg_now_total, "seg_sv_total": seg_sv_total,
           "cov_now_clean": cov_now_clean, "cov_now_last": cov_now_last,
           "cov_sv_clean": cov_sv_clean, "cov_sv_last": cov_sv_last,
           "sim_sv_median": median(sim_sv), "sim_grid_median": median(sim_grid),
           "n_sim_sv": len(sim_sv), "n_sim_grid": len(sim_grid),
           "seglen_sv": dict(seglen_sv), "seglen_grid": dict(seglen_grid),
           "uniq": {"mismatch_cols": n_mismatch_cols,
                    "uniq_grids": n_uniq_grids,
                    "uniq_with_punct": n_uniq_with_punct,
                    "v3_bottom_pct": now_pct,
                    "v3_bottom_pct_after": now_pct + add_pct},
           "examples": examples}
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print("\n-> %s" % a.out)
    print("耗时 %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
