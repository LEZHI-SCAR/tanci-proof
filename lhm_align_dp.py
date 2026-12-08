# -*- coding: utf-8 -*-
"""《榴花梦》誊印 ↔ 1998：**册级 DP 对齐器 v8**。

为什么必须换成 DP（而不是 v7 的对角线投票）
-------------------------------------------
实测（diag_lhm_geom.py）：
  * n_v / M = 684792 / 552888 = **1.238** —— 行与韵句**不是 1:1**；
  * 册内锚点斜率 dv/drow = 1.08 ~ 1.17 —— 韵句跑得比行快；
  * v7 的 `score(o) = Σ_i sim(line_i, verse_{o+i})` **步长写死为 1**，
    等于假设「行 ↔ 韵句 严格 1:1」，与数据不符 → 锐度掉、对不齐。

DP 模型
-------
对每一册，把该册的行序列 R[0..Nr) 与一个候选韵句区间 V[0..Nv) 做**全局单调对齐**：

    D[i][j] = max( D[i-1][j-1] + S[i-1][j-1] - thr,     行 i-1 ↔ 韵句 j-1
                    D[i-1][j]     - gapr,              行 i-1 未对齐（跳行）
                    D[i][j-1]     - gapv )             韵句 j-1 未对齐（跳韵句）

  * `S` = 多重集重合率（分母取**行长**，因为 OCR 掉字是常态）；
  * `thr` = 匹配门槛：相似度低于它的「匹配」净收益为负 → DP 会选择跳行；
  * `gapr` = 跳行罚分（大于 thr 的兜底量）；
  * `gapv` = 跳韵句罚分（默认 0：1998 侧多出的韵句是常态，不该罚）；
  * 三个转移项里 `D[i][j-1]` 造成行内串行依赖，用**前缀最大值**向量化：
        A[j] = max(D_prev[j-1] + S[j-1] - thr, D_prev[j] - gapr)
        D[i] = maximum.accumulate(A)          （gapv=0 时）
        D[i] = maximum.accumulate(A + j*gapv) - j*gapv   （gapv>0 时）
  * 回溯不需要额外指针数组：三个候选值任一等于 D[i][j] 即可确定前驱。

输出：work/lhm_align_page/line_map8.npz
  row2v / v2row / vconf / rowmeta（rowmeta = [页号, 行号]，供成品脚本精确回查）
"""
import os
import re
import sys
import json
import time
import argparse
import collections

import numpy as np
import opencc

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_line import load_v98_verses
from lhm_align_row7 import build_codes, sim_block, T2S, HAN

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")
NEG = -1e18


def load_rows(pages, min_len=3):
    """书序行序列：只取 k=='t'、汉字数 >= min_len、**跳过附册**的单元。

    返回 rows = [(汉字串, 页下标, 页内行下标)]
    """
    rows = []
    for pi, pg in enumerate(pages):
        if pg.get("aux"):
            continue
        for li, (t, k) in enumerate(zip(pg["u"], pg["k"])):
            if k != "t":
                continue
            h = "".join(HAN.findall(t))
            if len(h) < min_len:
                continue
            rows.append((h, pi, li))
    return rows


# --------------------------------------------------------------------------
# 锚点净化：册级锚点里有 3 册是**假锚点**（落在序/目录等非韵文区，
# 投票分只有 2.3~2.4），直接拿来定候选区间会把整册带偏。
# 办法：① 用投票分筛出可信锚点  ② 可信锚点拟合全局直线  ③ 坏锚点用直线值替换
#        ④ 强制单调  ⑤ 用**邻册插值**得到每行的先验（比全局直线准得多）
# --------------------------------------------------------------------------
def sanitize_anchors(vols, min_score=8.0, resid_tol=4000.0, max_iter=4):
    """vols: [(r0, r1, fname, info)] 已按册号排序。

    册级锚点里有少数是**假锚点**：投票落在序/目录等非韵文区
    （投票分只有 2.3~2.4），直接拿来定候选区间会把整册带偏。
    判据（两条任一命中即判为假）：
      ① 投票分 < 4（低分锚点几乎都是非韵文区）
      ② 相对全局直线的残差 > 4,000 韵句（位置系统性偏离）
    做法：投票分 >= min_score 的锚点做最小二乘直线 → 算残差 → 剔除离群 → 重拟合，
          迭代几轮；最后把假锚点的 v 替换成直线值，并强制单调。
    """
    if not vols:
        return vols, None
    nums = np.array([int(re.match(r"^(\d+)_", f).group(1)) for r0, r1, f, i in vols],
                    dtype=np.float64)
    vs = np.array([i["v"] for r0, r1, f, i in vols], dtype=np.float64)
    sc = np.array([i.get("score", 0.0) for r0, r1, f, i in vols], dtype=np.float64)
    ok = sc >= min_score
    coef = np.array([vs[ok].mean() if ok.any() else vs.mean(), 0.0])
    for _ in range(max_iter):
        if ok.sum() < 2:
            break
        A = np.vstack([np.ones(ok.sum()), nums[ok]]).T
        coef, *_ = np.linalg.lstsq(A, vs[ok], rcond=None)
        resid = np.abs(vs - (coef[0] + coef[1] * nums))
        med = np.median(resid[ok])
        mad = np.median(np.abs(resid[ok] - med)) * 1.4826
        new_ok = (sc >= min_score) & (resid <= max(resid_tol, 4.0 * mad))
        if new_ok.sum() < 2 or (new_ok == ok).all():
            ok = new_ok
            break
        ok = new_ok
    model_v = coef[0] + coef[1] * nums
    bad = ~ok
    v_clean = np.where(bad, model_v, vs)
    for i in range(1, len(v_clean)):
        if v_clean[i] <= v_clean[i - 1]:
            v_clean[i] = v_clean[i - 1] + 1.0
    cleaned = []
    for i, (r0, r1, f, info) in enumerate(vols):
        info = dict(info)
        info["v_clean"] = float(v_clean[i])
        info["bad"] = bool(bad[i])
        info["resid"] = float(abs(vs[i] - model_v[i]))
        cleaned.append((r0, r1, f, info))
    return cleaned, {"coef": [float(coef[0]), float(coef[1])],
                     "bad_vols": [(cleaned[i][2][:26], round(float(vs[i])),
                                   round(float(model_v[i])), cleaned[i][3].get("score"))
                                  for i in range(len(cleaned)) if cleaned[i][3]["bad"]]}


def prior_curve(cleaned, r0, r1, slope):
    """用**好锚点**在行空间上插值，给出该册行区间 [r0,r1) 的先验 (v_at_r0, v_at_r1)。

    锚点自带 (row, v)：row 是册内窗口起始行号，v 是该行对应的韵句。
    假锚点不参与插值。
    """
    pts = [(i["row"], i["v_clean"]) for r0_, r1_, f, i in cleaned if not i["bad"]]
    if not pts:
        pts = [(i["row"], i["v_clean"]) for r0_, r1_, f, i in cleaned]
    prev = None
    nxt = None
    for row, v in pts:
        if row <= r0:
            prev = (row, v)
        if row >= r1 and nxt is None:
            nxt = (row, v)
    if prev and nxt and nxt[0] > prev[0]:
        v0 = prev[1] + (nxt[1] - prev[1]) * (r0 - prev[0]) / (nxt[0] - prev[0])
        v1 = prev[1] + (nxt[1] - prev[1]) * (r1 - prev[0]) / (nxt[0] - prev[0])
    elif prev:
        v0 = prev[1] + (r0 - prev[0]) * slope
        v1 = prev[1] + (r1 - prev[0]) * slope
    elif nxt:
        v0 = nxt[1] - (nxt[0] - r0) * slope
        v1 = nxt[1] - (nxt[0] - r1) * slope
    else:
        v0 = v1 = 0.0
    return v0, v1


def dp_align(S, thr, gapr, gapv, return_end=False):
    """全局单调对齐。S:(Nr,Nv) float32 -> (row2v, conf)

    row2v[i] = 行 i 对齐到的韵句**局部**下标（-1 = 未对齐）

    return_end=True 时额外返回 (row2v, conf, j_end)：
    j_end = 回溯结束时路径所在的最大列号，即**整条 DP 路径的终点**。
    册级级联需要它：路径末端可能停在若干个「跳过行」之后，
    max(row2v) 只反映最后一个**已匹配**行，比路径终点保守。
    """
    Nr, Nv = S.shape
    D = np.empty((Nr + 1, Nv + 1), dtype=np.float64)
    D[0, :] = 0.0
    jj = np.arange(Nv + 1, dtype=np.float64)
    for i in range(1, Nr + 1):
        s = S[i - 1]
        prev = D[i - 1]
        A = np.empty(Nv + 1, dtype=np.float64)
        A[0] = prev[0] - gapr
        np.maximum(prev[:-1] + s - thr, prev[1:] - gapr, out=A[1:])
        if gapv == 0.0:
            D[i] = np.maximum.accumulate(A)
        else:
            E = np.maximum.accumulate(A + jj * gapv)
            D[i] = E - jj * gapv

    # ---- 回溯 ----
    row2v = np.full(Nr, -1, dtype=np.int32)
    conf = np.zeros(Nr, dtype=np.float32)
    i, j = Nr, Nv
    tol = 1e-9
    j_end = Nv          # 路径在**最后一行**所处的列（= 路径最右端）
    while i > 0:
        if j >= 1:
            c_match = D[i - 1][j - 1] + S[i - 1][j - 1] - thr
            c_verse = D[i][j - 1] - gapv
        else:
            c_match = NEG
            c_verse = NEG
        c_row = D[i - 1][j] - gapr
        best = max(c_match, c_row, c_verse)
        sc = max(1.0, abs(best))
        if c_match >= best - tol * sc:
            row2v[i - 1] = j - 1
            conf[i - 1] = float(S[i - 1][j - 1])
            i -= 1
            j -= 1
        elif c_row >= best - tol * sc:
            i -= 1
        else:
            j -= 1
        if i == Nr:
            j_end = j
    if return_end:
        return row2v, conf, j_end
    return row2v, conf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base3.json"))
    ap.add_argument("--anchor", default=os.path.join(OUTDIR, "vol_anchor3.json"))
    ap.add_argument("--out", default=os.path.join(OUTDIR, "line_map8.npz"))
    ap.add_argument("--report", default=os.path.join(BASE, "logs", "lhm_align_dp_report.json"))
    ap.add_argument("--thr", type=float, default=0.34, help="匹配门槛")
    ap.add_argument("--gapr", type=float, default=0.18, help="跳行罚分")
    ap.add_argument("--gapv", type=float, default=0.0, help="跳韵句罚分")
    ap.add_argument("--pad", type=int, default=1200, help="候选区间余量（韵句）")
    ap.add_argument("--slope", type=float, default=1.25, help="无锚点时的兜底斜率")
    ap.add_argument("--min-score", type=float, default=8.0,
                    help="低于此投票分的锚点视为假锚点，改用直线先验")
    ap.add_argument("--den", default="min", choices=("row", "min", "geo", "max"),
                    help="相似度分母口径")
    ap.add_argument("--only-vol", default="", help="只跑指定册（按册号，如 16）")
    ap.add_argument("--max-vol", type=int, default=0)
    ap.add_argument("--dump", type=int, default=0)
    a = ap.parse_args()

    t0 = time.time()
    print("加载 ...", flush=True)
    verses = load_v98_verses(verbose=True)
    vtexts = [T2S.convert(v[1]) for v in verses]
    VB, VL, vmap = build_codes(vtexts, -1)
    n_v = len(vtexts)
    print("  1998 韵句 %d (%.0fs)" % (n_v, time.time() - t0), flush=True)

    d = json.load(open(a.base, encoding="utf-8"))
    pages = d["pages"]
    rows = load_rows(pages)
    M = len(rows)
    rtexts = [T2S.convert(r[0]) for r in rows]
    RB, RL, _ = build_codes(rtexts, -1, vmap)
    print("  正文行 %d (%.0fs)" % (M, time.time() - t0), flush=True)

    anchors = {}
    if os.path.exists(a.anchor):
        anchors = json.load(open(a.anchor, encoding="utf-8"))
        print("  册级锚点 %d 个" % len(anchors), flush=True)

    row2v = np.full(M, -1, dtype=np.int32)
    vconf = np.full(M, -1.0, dtype=np.float32)
    v2row = np.full(n_v, -1, dtype=np.int32)

    # 按锚点里的 r0/r1 切册
    vols = []
    for f, info in anchors.items():
        if "附册" in f:
            continue
        vols.append((info.get("r0", -1), info.get("r1", -1), f, info))
    vols.sort()
    # 锚点缺失的册：按行序补齐（用行序的册边界）
    if not vols:
        print("  ⚠ 无锚点，按整书做一次全局 DP")
        vols = [(0, M, "_all_", {"v": 0, "row": 0})]

    stats = []
    prev_end_v = 0
    cleaned, model = sanitize_anchors(vols, a.min_score)
    if model and model["bad_vols"]:
        print("  ⚠ 假锚点 %d 册已用直线先验替换：%s"
              % (len(model["bad_vols"]),
                 "、".join("%s(实际V%d→先验V%d,投票%.1f)" % b
                           for b in model["bad_vols"][:8])), flush=True)
    for vi, (r0, r1, f, info) in enumerate(cleaned):
        if a.max_vol and vi >= a.max_vol:
            break
        if a.only_vol:
            want = set(x.strip() for x in a.only_vol.split(","))
            if not any(re.match(r"^%s_" % re.escape(w), f) for w in want):
                continue
        if r0 < 0 or r1 <= r0:
            continue
        Nr = r1 - r0
        if Nr < 8:
            continue
        # 候选区间：邻册插值先验 ± 余量
        pv0, pv1 = prior_curve(cleaned, r0, r1, a.slope)
        v_lo = int(round(pv0)) - a.pad
        v_hi = int(round(pv1)) + a.pad
        v_lo = max(0, v_lo)
        v_hi = min(n_v, max(v_lo + Nr, v_hi))
        if v_hi - v_lo < Nr:
            v_hi = min(n_v, v_lo + Nr)

        S = sim_block(RB[r0:r1], VB[v_lo:v_hi], RL[r0:r1], VL[v_lo:v_hi], a.den)
        row2v_loc, conf = dp_align(S, a.thr, a.gapr, a.gapv)
        matched = int((row2v_loc >= 0).sum())
        for i in range(Nr):
            j = row2v_loc[i]
            if j >= 0:
                row2v[r0 + i] = v_lo + j
                vconf[r0 + i] = conf[i]
                v2row[v_lo + j] = r0 + i
        ms = float(conf[row2v_loc >= 0].mean()) if matched else 0.0
        # 分数分布（用于定阈值）：匹配对 vs 未匹配行的最优候选
        if matched:
            mc = np.sort(conf[row2v_loc >= 0])
            p10 = float(np.percentile(mc, 10))
            p50 = float(np.percentile(mc, 50))
            p90 = float(np.percentile(mc, 90))
        else:
            p10 = p50 = p90 = 0.0
        last_v = int(row2v_loc.max()) if matched else -1
        if last_v >= 0:
            prev_end_v = v_lo + last_v
        stats.append({"f": f, "r0": r0, "r1": r1, "rows": Nr,
                      "v_lo": v_lo, "v_hi": v_hi,
                      "anchor_v": int(info["v_clean"]), "matched": matched,
                      "match_rate": round(matched / max(1, Nr), 4),
                      "mean_sim": round(ms, 4),
                      "p10": round(p10, 4), "p50": round(p50, 4), "p90": round(p90, 4),
                      "end_v": (v_lo + last_v) if last_v >= 0 else -1})
        print("  册%3d/%d %-30s 行%6d..%6d  V%7d..%7d  匹配%5d (%.1f%%) 均值%.3f "
              "[p10 %.2f p50 %.2f p90 %.2f]"
              % (vi + 1, len(vols), f[:30], r0, r1, v_lo, v_hi,
                 matched, 100.0 * matched / max(1, Nr), ms, p10, p50, p90), flush=True)
        if a.only_vol and a.dump:
            print("\n--- 抽样（行 -> 韵句）---")
            shown = 0
            for i in range(0, Nr, max(1, Nr // 30)):
                j = int(row2v_loc[i])
                if j < 0:
                    print("    行%-6d [未对齐] %s" % (r0 + i, rows[r0 + i][0][:14]))
                else:
                    print("    行%-6d -> V%-7d %.2f | %-14s || %s"
                          % (r0 + i, v_lo + j, conf[i], rows[r0 + i][0][:14],
                             vtexts[v_lo + j]))
                shown += 1
                if shown >= 40:
                    break
        del S

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    rowmeta = np.array([[r[1], r[2]] for r in rows], dtype=np.int32)
    np.savez_compressed(a.out, row2v=row2v, v2row=v2row, vconf=vconf, rowmeta=rowmeta)
    nmatch = int((row2v >= 0).sum())
    print("\n对齐行 %d / %d（%.1f%%），覆盖韵句 %d / %d（%.1f%%），用时 %.0fs"
          % (nmatch, M, 100.0 * nmatch / max(1, M),
             int((v2row >= 0).sum()), n_v,
             100.0 * (v2row >= 0).sum() / max(1, n_v), time.time() - t0))
    if nmatch:
        print("  匹配对相似度：中位 %.3f，均值 %.3f"
              % (float(np.median(vconf[row2v >= 0])), float(vconf[row2v >= 0].mean())))
    with open(a.report, "w", encoding="utf-8") as f:
        json.dump({"rows": M, "verses": n_v, "matched": nmatch,
                   "match_rate": round(nmatch / max(1, M), 4),
                   "thr": a.thr, "gapr": a.gapr, "gapv": a.gapv,
                   "pad": a.pad, "per_vol": stats}, f, ensure_ascii=False, indent=1)
    print("  -> %s" % a.out)


if __name__ == "__main__":
    main()
