# -*- coding: utf-8 -*-
"""**未对齐块的整体求解**：把连续的未对齐行**成块**交给局部 DP 对齐（E-4j）

════════════════════════════════════════════════════════════════════
背景（`probe_e20`~`probe_e26` 全链实测）
════════════════════════════════════════════════════════════════════
· 誊印本 v3 机械校对版全书 563,186 列里：
  - 「无 `ri`」只有 10,377 列（1.84%），且**全是正常过滤**
    （附册页 4,257 + 汉字<3 短行 6,120）⇒ **不是对齐表的锅**；
  - 「有 `ri` 但 `row2v[ri] < 0`」有 **32,739 行（5.81%）** ⇒ **主因**。
· 未对齐行在行号上构成 **6,975 个连续块**：
  - 4,103 个短块（≤3 行）、1,561 个大块（≥4 行）；
  - 最大块 = **1,013 行** = 卷一的「序」（1998 底本没有《序》⇒ 物理不可对齐）。
· 逐行贪心认领（`lhm_align_claim.py`）**每块最多只能认领 1 行**
  ⇒ 因为块内所有行共享同一对韵句号边界，块内多行会互相越界。
  实测：贪心认领 3,642 行但留下 **17 处单调性违例**；
  收紧到严格单调后只剩 **85 行**（正确但几乎无用）。
· ★ **块内多行本来是可以同时认领的** ——
  实测 4 行小块的内容是**正常七言韵句**（如「欺我英能不只道」「碧芳住步微一笑」），
  底本里它们只是**没被全局 DP 选中**。

════════════════════════════════════════════════════════════════════
本脚本的做法：块级局部 DP
════════════════════════════════════════════════════════════════════
对每个未对齐块 [s, e]：
  1. 取该块**左右两侧已对齐的韵句号**为硬边界（lo, hi）；
  2. 在 (lo, hi) 内选一个**候选韵句区间**（由块的大小决定跨度）；
  3. 用与全局 DP **同口径**的 LCS 相似度构造 S 矩阵，
     跑**局部单调 DP**（与 `lhm_align_dp.dp_align` 同算法），
     得到块内每行的韵句号；
  4. 只接受**块内所有行都匹配上**、且**分数达标**、且**不越界**的结果；
     ⇒ 天然保证全局单调（块是连续的，块内单调 + 块间由边界隔开）。

★ 判据一致性铁律：局部 DP 必须与全局 DP **同口径**
  —— 都用 `sim_block_lcs(..., den_mode="min")` + `dp_align` 的同一套 DP。
"""
import os
import re
import sys
import json
import time
import argparse
import collections

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_dp import load_rows, dp_align
from lhm_align_line import load_v98_verses
from lhm_align_row7 import T2S, build_codes
from lhm_sim2 import sim_block_lcs

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")
HAN = re.compile(r"[\u3400-\u9fff]")


def find_blocks(row2v):
    """返回 [(start, end)] 连续未对齐行块（含端点）。"""
    blocks = []
    start = None
    for i in range(len(row2v)):
        if int(row2v[i]) < 0:
            if start is None:
                start = i
        else:
            if start is not None:
                blocks.append((start, i - 1))
                start = None
    if start is not None:
        blocks.append((start, len(row2v) - 1))
    return blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base3.json"))
    ap.add_argument("--align", default=os.path.join(OUTDIR, "line_map12m.npz"))
    ap.add_argument("--out", default=os.path.join(OUTDIR, "line_map12mb.npz"))
    ap.add_argument("--report", default=os.path.join(BASE, "logs", "lhm_block_report.json"))
    ap.add_argument("--thr", type=float, default=0.30,
                    help="局部 DP 的匹配阈值（与全局 DP 同量级）")
    ap.add_argument("--gapr", type=float, default=0.0, help="跳行惩罚")
    ap.add_argument("--gapv", type=float, default=0.0, help="跳韵句惩罚")
    ap.add_argument("--min-score", type=float, default=0.85,
                    help="块内每行认领的最低相似度")
    ap.add_argument("--span", type=int, default=12,
                    help="块内可用的候选韵句跨度上限（块大小的倍数）")
    ap.add_argument("--max-block", type=int, default=60,
                    help="超过此长度的块不处理（序/大段缺失，物理不可对齐）")
    ap.add_argument("--reverse-vols", default="77")
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    d = json.load(open(a.base, encoding="utf-8"))
    pages = d["pages"]
    rows = load_rows(pages)
    rtexts = [T2S.convert(r[0]) for r in rows]

    z = np.load(a.align)
    row2v = z["row2v"].copy()
    v2row = z["v2row"].copy()
    vconf = z["vconf"].copy() if "vconf" in z.files else np.full(len(row2v), -1.0, np.float32)
    rowmeta = z["rowmeta"]
    M = min(len(rows), len(row2v))

    verses = load_v98_verses(verbose=True)
    vtexts = [T2S.convert(v[1]) for v in verses]
    n_v = len(vtexts)
    VB, VL, vmap = build_codes(vtexts, -1)
    RB, RL, _ = build_codes([T2S.convert(r[0]) for r in rows[:M]], -1, mp=vmap)
    n_codes = len(vmap)
    print("  誊印行 %d   1998 韵句 %d" % (M, n_v), flush=True)

    # 倒序册
    rev_vols = set(int(x) for x in a.reverse_vols.split(",") if x.strip())
    vol_of_row = np.full(M, -1, dtype=np.int64)
    for ri in range(M):
        pi = int(rowmeta[ri][0])
        if pi < len(pages):
            m = re.search(r"第([一二三四五六七八九十百零]+)冊", pages[pi].get("f", ""))
            if m:
                vol_of_row[ri] = _cn2int(m.group(1))
    row_is_rev = np.array([vol_of_row[ri] in rev_vols for ri in range(M)])

    blocks = find_blocks(row2v)
    print("  未对齐块：%d（其中长度 ≤ %d 的可处理）"
          % (len(blocks), a.max_block), flush=True)
    blen = collections.Counter(b[1] - b[0] + 1 for b in blocks)
    print("  块长分布（前 8）：%s"
          % dict(sorted(blen.items())[:8]))

    # 每行的左右已对齐韵句号
    prev_v = np.full(M, -1, dtype=np.int64)
    next_v = np.full(M, n_v, dtype=np.int64)
    last = -1
    for i in range(M):
        prev_v[i] = last
        if int(row2v[i]) >= 0:
            last = int(row2v[i])
    last = n_v
    for i in range(M - 1, -1, -1):
        next_v[i] = last
        if int(row2v[i]) >= 0:
            last = int(row2v[i])

    n_claimed = 0
    n_blocks_ok = 0
    n_blocks_skip = 0
    hist = collections.Counter()
    applied_rows = []

    for bi, (s, e) in enumerate(blocks):
        nb = e - s + 1
        if nb > a.max_block:
            n_blocks_skip += 1
            continue
        lo = int(prev_v[s]) + 1
        hi = int(next_v[e])
        if hi <= lo:
            n_blocks_skip += 1
            continue
        # 候选韵句区间：块大小 + span 余量，且不越 (lo, hi)
        span = min(hi - lo, nb + a.span)
        if span <= 0:
            n_blocks_skip += 1
            continue
        # 候选起点：优先贴 lo（DP 会自行向右找）
        best = None
        for v0 in range(lo, min(hi, lo + max(1, nb)) + 1):
            v1 = min(n_v, v0 + span)
            if v1 <= v0:
                break
            # ★ 与全局 DP 同口径：S[行, 韵句] = LCS 相似度
            S = sim_block_lcs(RB[s:e + 1], VB[v0:v1],
                              RL[s:e + 1], VL[v0:v1],
                              den_mode="min", W=0, n_codes=n_codes)
            # ★ 与全局 DP 同算法：局部单调 DP
            r2v_loc, conf = dp_align(S, a.thr, a.gapr, a.gapv)
            got = [int(x) for x in r2v_loc if int(x) >= 0]
            if len(got) < nb:
                continue
            if min(conf[x] for x in range(nb) if int(r2v_loc[x]) >= 0) < a.min_score:
                continue
            # 全块单调（dp_align 保证）+ 落在 (lo, hi) 内
            vs = [v0 + int(x) for x in r2v_loc]
            if any(v < lo or v >= hi for v in vs):
                continue
            if any(vs[i] >= vs[i + 1] for i in range(len(vs) - 1)):
                continue
            best = (vs, [float(conf[i]) for i in range(nb)], S)
            break
        if best is None:
            n_blocks_skip += 1
            continue
        vs, cs, S = best
        # 应用：写回 row2v / v2row / vconf
        for k in range(nb):
            ri = s + k
            v = vs[k]
            row2v[ri] = v
            v2row[v] = ri
            vconf[ri] = cs[k]
            n_claimed += 1
            hist[cs[k] // 0.05 * 0.05] += 1
            applied_rows.append((ri, v, cs[k]))
        n_blocks_ok += 1
        if a.debug and n_blocks_ok <= 10:
            print("    块 %d（ri %d..%d, %d 行）→ v %s  conf %s"
                  % (bi, s, e, nb, vs, ["%.3f" % c for c in cs]), flush=True)
        if (bi + 1) % 1000 == 0:
            print("    块 %d/%d  已认领 %d 行  用时 %.0fs"
                  % (bi + 1, len(blocks), n_claimed, time.time() - t0),
                  flush=True)

    # ---- 复核 ----
    al = [(int(row2v[i]), i) for i in range(M) if int(row2v[i]) >= 0]
    bad = sum(1 for k in range(len(al) - 1) if al[k + 1][0] <= al[k][0])
    dec_real = 0
    run_prev_v = -1
    run_prev_rev = False
    for ri in range(M):
        v = int(row2v[ri])
        if v < 0:
            continue
        if row_is_rev[ri]:
            if run_prev_rev and v >= run_prev_v:
                dec_real += 1
            run_prev_rev = True
        else:
            if (not run_prev_rev) and run_prev_v >= 0 and v <= run_prev_v:
                dec_real += 1
            run_prev_rev = False
        run_prev_v = v

    np.savez_compressed(a.out, row2v=row2v, v2row=v2row, vconf=vconf,
                        rowmeta=rowmeta)
    print()
    print("  ★ 块级 DP 认领结果：%d 行 / %d 行（%d 块成功 / %d 块跳过）"
          % (n_claimed, nb, n_blocks_ok, n_blocks_skip))
    print("  命中行 %d / %d（%.2f%%）"
          % (int((row2v >= 0).sum()), M, 100.0 * (row2v >= 0).sum() / M))
    print("  全局单调性违例（豁免倒序册）：%d 处 %s"
          % (dec_real, "✓" if dec_real == 0 else "✗"))
    print("  （未豁免原始 diff 计数 %d 处，含册77 倒序假违例）" % bad)
    print("  相似度分布：%s" % {("%.2f" % k): v for k, v in sorted(hist.items())})
    print("  -> %s" % a.out)
    json.dump({"n_blocks": len(blocks), "n_blocks_ok": n_blocks_ok,
               "n_blocks_skip": n_blocks_skip, "n_claimed": n_claimed,
               "hit": int((row2v >= 0).sum()), "rows": M,
               "mono_violations": dec_real, "mono_violations_raw": bad,
               "sim_hist": {("%.2f" % k): v for k, v in sorted(hist.items())},
               "params": {"thr": a.thr, "gapr": a.gapr, "gapv": a.gapv,
                          "min_score": a.min_score, "span": a.span,
                          "max_block": a.max_block}},
              open(a.report, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("用时 %.0fs" % (time.time() - t0))


_CN = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7,
       "八": 8, "九": 9}


def _cn2int(s):
    total = 0
    if "百" in s:
        a, b = s.split("百", 1)
        total += _CN.get(a, 1) * 100
        s = b
    if "十" in s:
        a, b = s.split("十", 1)
        total += _CN.get(a, 1) * 10
        s = b
    if s:
        total += _CN.get(s, 0)
    return total


if __name__ == "__main__":
    main()
