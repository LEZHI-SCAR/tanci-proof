# -*- coding: utf-8 -*-
"""**测量式锚点重建** —— 用直接观测替代投票启发式。

为什么必须重建
--------------
原锚点（`vol_anchor3.json`）来自 v7 时代的「对角投票」，其致命假设是
「行 ↔ 韵句 1:1」。全书实际 n_v/M = 1.2384，
于是投票分选出来的「最优对角线」系统性偏斜：
  * 55/180 册相对全局直线残差 > 4,000；
  * 册165 残差 -514,677、册168 残差 -199,290（投票分 2.28 / 2.38，本该被刷掉，
    但 `sanitize` 的「插值残差」阈值太松而放过）；
  * 册67 的锚点 v=246,985 **本身是对的**（暴力探针实测 V246,964），
    真正错的是册66 的 253,417（高了约 7,000）。
    → 「倒退锚点」判据把责任判错了边：它假定**前一个**锚点总是好的。
    纯启发式修正无法判断该动哪一边，必须**逐册实测**。

方法
----
对每册 i：
  1. 在册内取 K=5 个探针行 p_j（均匀分布，避开首尾）；
  2. 对整段候选韵句区间 [v_a - P, v_a + P] 算相似度矩阵 S(5, 2P)；
  3. 每个探针行取 Top-K 候选；
  4. **RANSAC 一致性拟合**：枚举候选点对，求出隐含直线 (a, b)，
     统计有多少个探针行的候选落在该直线附近（容差 tol），
     取共识最大者 —— 这就同时定出了
        · 该册的真实斜率 a（不预设，落在 [0.9, 1.6] 内）
        · 该册的真实起点 v（截距）
  5. 输出 (row_mid, v_measured) 与可靠性。

为什么不直接取每行 argmax
--------------------------
曲牌名（第一套 鹊桥仙…）与套语会在全书重复 hundreds 次，
单行 argmax 很容易撞到「别处的同一句曲牌」。
用多探针 + 直线共识可以把这种假匹配挤掉：
孤证（只有 1 个探针支持）不计入共识。

输出：work/lhm_align_page/vol_anchor6.json
"""
import os
import re
import sys
import json
import time
import argparse

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_dp import load_rows
from lhm_align_line import load_v98_verses
from lhm_align_row7 import build_codes, sim_block, T2S

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")


def pick_candidates(S, topk=8, min_score=0.55):
    """每个探针行取 Top-K 候选（局部极大 + 分数下限）。"""
    out = []
    for j in range(S.shape[0]):
        row = S[j]
        # 局部极大（比左右邻居都大）里再取分数高的
        left = np.concatenate(([-1.0], row[:-1]))
        right = np.concatenate((row[1:], [-1.0]))
        ismax = (row >= left) & (row >= right) & (row >= min_score)
        idx = np.flatnonzero(ismax)
        if idx.size == 0:
            idx = np.flatnonzero(row >= min_score)
        if idx.size == 0:
            out.append(np.array([], dtype=np.int64))
            continue
        vals = row[idx]
        order = np.argsort(-vals)[:topk]
        out.append(idx[order])
    return out


def ransac_line(cands, ps, tol=260.0, slope_lo=0.90, slope_hi=1.60):
    """在候选点里找共识最大的直线，返回 (支持数, a, b)。

    cands[j] = 该探针行的候选**韵句下标**数组
    ps[j]    = 该探针行的行号
    """
    K = len(cands)
    total = sum(len(c) for c in cands)
    if total < 2:
        return None
    pts = []
    for j in range(K):
        for c in cands[j]:
            pts.append((ps[j], int(c)))
    best = (0, None, None)
    n = len(pts)
    for i in range(n):
        p0, v0 = pts[i]
        for j in range(i + 1, n):
            p1, v1 = pts[j]
            if p1 == p0:
                continue
            a = (v1 - v0) / float(p1 - p0)
            if not (slope_lo <= a <= slope_hi):
                continue
            b = v0 - a * p0
            # 统计各探针行的支持（每行取离直线最近的候选）
            sup = 0
            for k in range(K):
                if cands[k].size == 0:
                    continue
                d = np.abs(cands[k] - (a * ps[k] + b))
                if d.min() <= tol:
                    sup += 1
            if sup > best[0]:
                best = (sup, a, b)
    return best


def load_vol_starts():
    """从 volmark_pairs.json 取 360 个卷的**起始韵句号**。

    1998 排印本每卷卷首有「第X卷」版式标记（每卷 2~16 条），
    该卷所有标记里韵句号最小的那条 = 该卷的起点。
    实测：卷号 → 起始韵句 **严格递增**（360 卷无一例外）。
    """
    p = os.path.join(OUTDIR, "volmark_pairs.json")
    v98 = json.load(open(p, encoding="utf-8"))["v98"]
    st = {}
    for v, vn, lab in v98:
        st[vn] = min(st.get(vn, v), v)
    inv = sorted(st.items(), key=lambda x: x[0])
    return {vn: s for vn, s in inv}


def struct_prior(vol_start, k, r0, r1, row_a, n_v):
    """结构先验：誊印册 k ↔ 1998 卷 (2k-1, 2k)。

    册 k 的韵句范围 = [start(2k-1), start(2k+1))，
    在行空间线性内插得到 row_a 处的期望韵句号。
    校验：与 154 册实测锚点比对，中位偏差 **-128** 韵句、MAD 108。
    """
    a, b = 2 * k - 1, 2 * k + 1
    if a not in vol_start:
        return None
    s_lo = vol_start[a]
    s_hi = vol_start.get(b)
    if s_hi is None:
        s_hi = n_v
    if r1 <= r0:
        return float(s_lo)
    return s_lo + (s_hi - s_lo) * (row_a - r0) / float(r1 - r0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base3.json"))
    ap.add_argument("--anchor", default=os.path.join(OUTDIR, "vol_anchor3.json"))
    ap.add_argument("--out", default=os.path.join(OUTDIR, "vol_anchor6.json"))
    ap.add_argument("--report", default=os.path.join(BASE, "logs", "vol_anchor6_report.json"))
    ap.add_argument("--nprobe", type=int, default=5)
    ap.add_argument("--pad", type=int, default=9000)
    ap.add_argument("--tol", type=float, default=260.0)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--min-score", type=float, default=0.55)
    ap.add_argument("--min-sup", type=int, default=3, help="至少几个探针行达成共识")
    ap.add_argument("--only-vol", type=int, default=0, help="只测这一册（调试用）")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--center-struct", action="store_true",
                    help="以**卷结构先验**为搜索中心（而非原锚点）—— "
                         "用于原锚点已知失真的册")
    ap.add_argument("--pad-struct", type=int, default=11000,
                    help="结构先验中心下的搜索半宽")
    ap.add_argument("--retry-failed", action="store_true",
                    help="只处理 measured=False 的册")
    a = ap.parse_args()

    t0 = time.time()
    verses = load_v98_verses(verbose=False)
    vtexts = [T2S.convert(v[1]) for v in verses]
    VB, VL, vmap = build_codes(vtexts, -1)
    n_v = len(vtexts)
    print("1998 韵句 %d (%.0fs)" % (n_v, time.time() - t0), flush=True)

    d = json.load(open(a.base, encoding="utf-8"))
    rows = load_rows(d["pages"])
    M = len(rows)
    rtexts = [T2S.convert(r[0]) for r in rows]
    RB, RL, _ = build_codes(rtexts, -1, vmap)
    print("誊印行 %d (%.0fs)" % (M, time.time() - t0), flush=True)

    anchors = json.load(open(a.anchor, encoding="utf-8"))
    vols = []
    for f, info in anchors.items():
        if "附册" in f:
            continue
        m = re.match(r"^(\d+)_", f)
        vols.append((int(m.group(1)), f, info))
    vols.sort()

    out = {}
    report = []
    vol_start = load_vol_starts()
    if a.resume and os.path.exists(a.out):
        out = json.load(open(a.out, encoding="utf-8"))
        print("  ⓘ 续跑，已完成 %d 册" % len(out), flush=True)

    for num, f, info in vols:
        if a.only_vol and num != a.only_vol:
            continue
        if a.retry_failed and out.get(f, {}).get("measured"):
            continue
        if f in out and out[f].get("measured") and not a.retry_failed:
            continue
        r0, r1 = info["r0"], info["r1"]
        Nr = r1 - r0
        v_a = int(info["v"])
        row_a = int(info.get("row", r0))
        if Nr < 40:
            continue

        # 探针行：册内均匀分布，避开首尾各 8%
        ps = []
        for j in range(a.nprobe):
            frac = 0.08 + 0.84 * (j + 0.5) / a.nprobe
            ps.append(r0 + int(Nr * frac))
        ps = sorted(set(ps))

        center = v_a
        if a.center_struct:
            sp = struct_prior(vol_start, num, r0, r1, row_a, n_v)
            if sp is not None:
                center = int(round(sp))
        pad = a.pad_struct if a.center_struct else a.pad
        lo = max(0, center - pad)
        hi = min(n_v, center + pad)
        rb = RB[ps]
        rl = RL[ps]
        vb = VB[lo:hi]
        vl = VL[lo:hi]
        S = sim_block(rb, vb, rl, vl, den_mode="min")

        cands_rel = pick_candidates(S, a.topk, a.min_score)
        cands = [c + lo for c in cands_rel]
        r = ransac_line(cands, ps, tol=a.tol)
        if r is None:
            out[f] = dict(info)
            out[f]["measured"] = False
            out[f]["meas_note"] = "无候选"
            report.append((num, v_a, None, None, 0, 0))
            continue
        sup, aa, bb = r
        if sup < a.min_sup:
            out[f] = dict(info)
            out[f]["measured"] = False
            out[f]["meas_note"] = "共识不足 sup=%d" % sup
            out[f]["meas_slope"] = float(aa) if aa else None
            report.append((num, v_a, None, aa, sup, len(ps)))
            continue

        # 用共识直线在锚点行处的取值作为实测 v
        v_meas = aa * row_a + bb
        rec = dict(info)
        rec["v_orig"] = float(info["v"])
        rec["v"] = float(round(v_meas))
        rec["v_clean"] = float(round(v_meas))
        rec["row"] = row_a
        rec["meas_slope"] = float(aa)
        rec["meas_sup"] = int(sup)
        rec["meas_nprobe"] = len(ps)
        rec["measured"] = True
        if a.center_struct:
            rec["struct_v"] = float(center)
        out[f] = rec
        report.append((num, v_a, round(v_meas), aa, sup, len(ps)))
        if num % 10 == 0 or abs(v_meas - v_a) > 3000:
            print("  册%3d  锚 V%-7d → 实测 V%-7d (Δ%+7.0f) 斜率 %.3f 共识 %d/%d"
                  % (num, v_a, v_meas, v_meas - v_a, aa, sup, len(ps)), flush=True)
        if num % 10 == 0:
            json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    n_ok = sum(1 for r in report if r[2] is not None)
    n_big = sum(1 for r in report if r[2] is not None and abs(r[2] - r[1]) > 3000)
    print("\n实测成功 %d / %d 册；其中偏移 >3000 的 %d 册" % (n_ok, len(report), n_big))
    print("耗时 %.0fs -> %s" % (time.time() - t0, a.out))
    json.dump(report, open(a.report, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
