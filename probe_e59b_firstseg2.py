# -*- coding: utf-8 -*-
"""E-59b：DP 首段问题的**两种修法对照**（只读核算，不改生产脚本）。

E-59 的样本结论
---------------
  放宽「首段锁定 v0」（允许首段落点 v0+1/v0+2）**方向错误**：
  逐条读句显示，这些行的**首联确实在行首**（只是 OCR 讹字多），
  例：行7641 首 7 字对 V8557 的 LCS=3/7=0.43，而 0.43 < MIN_SEG_CONF=0.5
  ⇒ 真正被拒的是**首段置信闸**，不是首段分配。
  若改用 v0+1 起切，讹字版首联的字会被**误算进第二联段** ⇒ 制造假异文。

两种修法
--------
  α（现状）：首段 = v0，且每段 conf ≥ 0.5
  β（已否证）：首段 ∈ {v0, v0+1, v0+2}，每段 conf ≥ 0.5
  γ（候选）：首段 = v0（**锚点不动**），仅**首段**允许 conf 低至 γ_min；
            其余段仍 ≥ 0.5；整体 LCS 增益 > 0；无抢占；单调

独立判据
--------
  「首联到底在不在行首」用**上一已匹配行的尾字**交叉验证：
  若上一行尾字与 v0 高度吻合 ⇒ 首联应属于上一行 ⇒ β 方向对；
  若上一行尾字与 v0 不吻合、而行首与 v0 部分吻合 ⇒ 首联在本行、只是讹字 ⇒ γ 方向对。

用法（环境 A）：
  D:/Python/Python314/python.exe probe_e59b_firstseg2.py
"""
import argparse
import collections
import json
import os
import re
import sys
import time

import numpy as np
import opencc

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_dp import load_rows
from lhm_align_line import load_v98_verses
from lhm_split_longrows import (SEG_MIN, SEG_MAX, MIN_SEG_CONF, MIN_TAIL,
                                MAX_SEG, MAX_GAP, MIN_GAIN, lcs_bits)

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
WORK = os.path.join(BASE, "work")
ALIGN = os.path.join(WORK, "lhm_align_page")
HAN = re.compile(r"[\u4e00-\u9fff]")
GAMMAS = (0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20)


def lcs_len(a, b):
    return lcs_bits(a, b)


def seg_best_conf(row, vtext, v_from=0):
    """行首切成某长度的段，对该韵句的最佳归一化 LCS conf 与对应长度。"""
    best, bs = 0.0, 0
    for sl in range(SEG_MIN, min(len(row), SEG_MAX) + 1):
        den = max(1.0, float(min(sl, len(vtext))))
        c = lcs_bits(row[:sl], vtext) / den
        if c > best:
            best, bs = c, sl
    return best, bs


def dp_split(row, vtexts, v0, hi, v2row, n_v, first_targets, first_min_conf):
    """与生产同构的 DP，但**首段**的 conf 闸可单独下调（first_min_conf）。"""
    L = len(row)
    cache = {}

    def lcs_seg(i, sl, vv):
        key = (i, sl, vv)
        r = cache.get(key)
        if r is None:
            r = lcs_bits(row[i:i + sl], vtexts[vv])
            cache[key] = r
        return r

    dpt = {}
    for vv in first_targets:
        if vv < 0 or vv >= n_v or vv > hi:
            continue
        if vv != v0 and v2row[vv] >= 0:
            continue
        for sl in range(SEG_MIN, min(L, SEG_MAX) + 1):
            sc = lcs_seg(0, sl, vv)
            if sc < 1:
                continue
            key = (sl, 0)
            cur = dpt.get(key)
            if cur is None or sc > cur[0]:
                dpt[key] = (sc, [(0, sl, vv, sc)])

    max_seg = min(MAX_SEG, max(1, L // 6))
    for j in range(1, max_seg + 1):
        for i in range(1, L + 1):
            prev = dpt.get((i, j - 1))
            if prev is None:
                continue
            lastv = prev[1][-1][2]
            gap_hi = min(hi, lastv + MAX_GAP)
            for sl in range(SEG_MIN, min(L - i, SEG_MAX) + 1):
                for vv in range(lastv + 1, gap_hi + 1):
                    if vv >= n_v:
                        break
                    if v2row[vv] >= 0:
                        continue
                    sc = lcs_seg(i, sl, vv)
                    if sc < 2:
                        continue
                    tot = prev[0] + sc
                    key = (i + sl, j)
                    cur = dpt.get(key)
                    if cur is None or tot > cur[0] or (tot == cur[0] and
                                                      len(prev[1]) + 1 < len(cur[1])):
                        dpt[key] = (tot, prev[1] + [(i, i + sl, vv, sc)])

    best = None
    for (i, j), (tot, path) in dpt.items():
        if j < 1 or L - i > MIN_TAIL:
            continue
        ok = True
        confs = []
        for si, (s0, s1, vv, sc) in enumerate(path):
            den = float(min(s1 - s0, len(vtexts[vv])))
            cf = sc / max(1.0, den)
            thr = first_min_conf if si == 0 else MIN_SEG_CONF
            if cf < thr:
                ok = False
                break
            confs.append(cf)
        if not ok:
            continue
        if best is None:
            best = (tot, path, confs)
            continue
        bt, bp, _ = best
        if (tot > bt or
                (tot == bt and len(path) < len(bp)) or
                (tot == bt and len(path) == len(bp) and (L - i) < (L - bp[-1][1]))):
            best = (tot, path, confs)

    if best is None:
        return None, 0, [], "B_DP无过门槛路径"
    tot, path, confs = best
    if len(path) <= 1:
        return None, 0, [], "D_只找到一段"
    best1 = 0
    for vv in first_targets:
        if vv < 0 or vv >= n_v or vv > hi:
            continue
        if vv != v0 and v2row[vv] >= 0:
            continue
        for sl in range(SEG_MIN, min(L, SEG_MAX) + 1):
            sc = lcs_seg(0, sl, vv)
            if sc > best1:
                best1 = sc
    if tot - best1 < MIN_GAIN:
        return None, 0, [], "C_增益不足"
    return path, tot, confs, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(WORK, "lhm_teng_base3.json"))
    ap.add_argument("--align", default=os.path.join(ALIGN, "line_map12mr.npz"))
    ap.add_argument("--split", default=os.path.join(ALIGN, "split_map.npz"))
    ap.add_argument("--out", default=os.path.join(BASE, "logs", "e59b_firstseg2.json"))
    ap.add_argument("--sample-out", default=os.path.join(BASE, "logs", "e59b_samples.txt"))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    t0 = time.time()
    verses = load_v98_verses(verbose=False)
    vtexts = [v[1] for v in verses]
    n_v = len(vtexts)
    d = json.load(open(a.base, encoding="utf-8"))
    rows = load_rows(d["pages"])
    t2s = opencc.OpenCC("t2s")
    rhan = ["".join(HAN.findall(t2s.convert(r[0]))) for r in rows]
    M = len(rhan)

    z = np.load(a.align, allow_pickle=True)
    row2v = z["row2v"]
    v2row = z["v2row"]
    sp = np.load(a.split, allow_pickle=True)
    split_rows = set(np.unique(sp["spl_ri"]).tolist())

    nxt_v = np.full(M, -1, dtype=np.int64)
    prev_v = np.full(M, -1, dtype=np.int64)
    last = -1
    for ri in range(M - 1, -1, -1):
        nxt_v[ri] = last
        v = int(row2v[ri])
        if v >= 0:
            last = v
    # prev_row[ri] = 上一「已认领行」的**行号**（不是韵句号）
    prev_row = np.full(M, -1, dtype=np.int64)
    last_r = -1
    for ri in range(M):
        prev_row[ri] = last_r
        if row2v[ri] >= 0:
            last_r = ri

    lens = np.array([len(h) for h in rhan])
    cand = [ri for ri in range(M)
            if lens[ri] > 7 and row2v[ri] >= 0 and ri not in split_rows]
    if a.limit:
        cand = cand[:a.limit]
    print("切分失败的长行：%d" % len(cand), flush=True)

    # ── 各 γ 阈值下的可救行数（方案 γ）──
    res_gamma = {g: [] for g in GAMMAS}
    res_beta = []
    cross = collections.Counter()      # 独立判据：首联在行首 vs 在上一行尾
    first_conf_hist = collections.Counter()

    for k, ri in enumerate(cand):
        if k % 2000 == 0:
            print("  %d/%d (%.0fs)" % (k, len(cand), time.time() - t0), flush=True)
        row = rhan[ri]
        L = len(row)
        v0 = int(row2v[ri])
        vnx = int(nxt_v[ri])
        hi = vnx - 1 if vnx > v0 else min(n_v - 1, v0 + 3)
        if hi <= v0:
            continue

        # 独立判据 A：行首 vs v0 的最佳段 conf
        c_head, sl_head = seg_best_conf(row, vtexts[v0])
        first_conf_hist[round(c_head, 1)] += 1
        # 独立判据 B：上一已匹配行的**尾 7 字** vs v0 的 conf
        pv = int(prev_row[ri])
        c_prev_tail = -1.0
        if pv >= 0:
            prow = rhan[pv]
            tail = prow[-7:] if len(prow) > 7 else prow
            c_prev_tail = lcs_bits(tail, vtexts[v0]) / max(1.0, float(len(vtexts[v0])))

        # 判据归档
        if c_head >= 0.40 and c_prev_tail < 0.40:
            cross["首联在本行(行首吻合、上一行尾不吻合)"] += 1
        elif c_head < 0.40 and c_prev_tail >= 0.40:
            cross["首联可能在上一行尾(上一行吻合、行首不吻合)"] += 1
        else:
            cross["两者都弱/都强(判据不可分)"] += 1

        # 方案 γ 扫描
        for g in GAMMAS:
            path, tot, confs, why = dp_split(
                row, vtexts, v0, hi, v2row, n_v, (v0,), g)
            if not path:
                continue
            lastv = path[-1][2]
            if vnx > 0 and lastv >= vnx:
                continue
            if any(v2row[p[2]] >= 0 for p in path[1:]):
                continue
            res_gamma[g].append({
                "ri": ri, "row": row, "L": L, "v0": v0, "vnx": int(vnx),
                "seg_v": [int(p[2]) for p in path],
                "seg_off": [(int(p[0]), int(p[1])) for p in path],
                "seg_conf": [round(c, 4) for c in confs],
                "tot": int(tot),
                "c_head": round(c_head, 4),
                "c_prev_tail": round(c_prev_tail, 4),
            })

        # 方案 β（首段可偏移）
        path, tot, confs, why = dp_split(
            row, vtexts, v0, hi, v2row, n_v, (v0, v0 + 1, v0 + 2), MIN_SEG_CONF)
        if path and path[0][2] != v0:
            if not (vnx > 0 and path[-1][2] >= vnx) and \
               not any(v2row[p[2]] >= 0 for p in path[1:]):
                res_beta.append({"ri": ri, "row": row, "v0": v0,
                                 "seg_v": [int(p[2]) for p in path],
                                 "seg_conf": [round(c, 4) for c in confs],
                                 "c_head": round(c_head, 4),
                                 "c_prev_tail": round(c_prev_tail, 4)})

    print("\n===== 独立判据交叉（首联归属）=====")
    for k, v in cross.most_common():
        print("  %-34s %6d  (%.1f%%)" % (k, v, 100.0 * v / max(1, len(cand))))
    print("\n  行首 vs v0 的最佳段 conf 分布（0.1 分箱）：")
    for k in sorted(first_conf_hist):
        print("    %.1f : %d" % (k, first_conf_hist[k]))

    print("\n===== 方案 γ：仅下调首段 conf 闸后的可救行数 =====")
    base = len(res_gamma[0.50])
    for g in GAMMAS:
        rows_ = res_gamma[g]
        newv = sum(len(r["seg_v"]) - 1 for r in rows_)
        c0 = np.array([r["seg_conf"][0] for r in rows_]) if rows_ else np.array([])
        print("  γ_min=%.2f : 可救 %5d 行（+%d）  新增认领韵句 %5d  首段conf中位 %.3f"
              % (g, len(rows_), len(rows_) - base, newv,
                 float(np.median(c0)) if len(c0) else -1.0))

    print("\n===== 方案 β（首段偏移）复核 =====")
    print("  可救 %d 行" % len(res_beta))
    if res_beta:
        agree = sum(1 for r in res_beta if r["c_head"] >= 0.40)
        print("  其中「行首确实吻合 v0」的：%d 行（%.0f%%）⇒ 偏移会把本行首联的字划给下一联"
              % (agree, 100.0 * agree / len(res_beta)))

    # ── γ_min=0.30 的样本导出（人工读句）──
    gsel = 0.30
    sel = res_gamma.get(gsel, [])
    with open(a.sample_out, "w", encoding="utf-8") as f:
        f.write("E-59b 方案 γ（首段conf 闸下调到 %.2f）样本 —— 供人工独立判读\n" % gsel)
        f.write("=" * 78 + "\n")
        f.write("判读要点：**第 2/3 段的边界是否落在正确的韵句上**\n")
        f.write("（首段是讹字较多的首联，conf 低属正常；关键看后面几段）\n")
        f.write("=" * 78 + "\n")
        for r in sel[:150]:
            f.write("\n行%d（%d 字）  v0=%d  vnx=%d   行首conf(v0)=%.3f  上一行尾conf(v0)=%.3f\n"
                    % (r["ri"], r["L"], r["v0"], r["vnx"], r["c_head"], r["c_prev_tail"]))
            f.write("  誊印行：%s\n" % r["row"])
            for j, (vv, off, cf) in enumerate(zip(r["seg_v"], r["seg_off"], r["seg_conf"])):
                f.write("  段%d [%2d,%2d) → V%d  conf=%.3f  韵句：%s\n"
                        % (j + 1, off[0], off[1], vv, cf, vtexts[vv]))
    print("\n样本已写出：%s" % a.sample_out)

    rep = {
        "n_failed_rows": len(cand),
        "cross": dict(cross),
        "first_conf_hist": {str(k): v for k, v in sorted(first_conf_hist.items())},
        "gamma": {str(g): {
            "n_rows": len(res_gamma[g]),
            "new_verses": sum(len(r["seg_v"]) - 1 for r in res_gamma[g]),
            "first_conf_median": float(np.median([r["seg_conf"][0] for r in res_gamma[g]]))
            if res_gamma[g] else -1.0,
        } for g in GAMMAS},
        "beta_rows": len(res_beta),
        "beta_agree_head": sum(1 for r in res_beta if r["c_head"] >= 0.40),
        "gamma030_sample": sel[:150],
        "beta_sample": res_beta[:60],
        "elapsed_s": round(time.time() - t0, 1),
    }
    json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("  -> %s  (%.0fs)" % (a.out, time.time() - t0))


if __name__ == "__main__":
    main()
