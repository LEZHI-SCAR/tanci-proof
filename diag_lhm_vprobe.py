# -*- coding: utf-8 -*-
"""**暴力定位**某一册的真实韵句位置 —— 用来判定册级锚点到底偏了多少。

为什么需要
----------
册67 在 v10 里命中率只有 42.1%（均值 0.250），邻册 67.6% / 75.8%，
其余册 95~98%。三种可能：
  (a) 册67 的锚点偏了（先验窗口错）；
  (b) 锚点没错，是 DP 本身在册67 失灵；
  (c) 先验曲线整体塌陷（册66/册68 的锚点其实也不对）。

单看锚点推不出来，必须**直接量真值**。
本脚本对指定册取若干探针行，在**宽范围**（默认 ±15000 韵句）里
逐韵句算相似度，取每行的最优命中 → 得到该行真实韵句号。

用法：
  python diag_lhm_vprobe.py --vol 67 [--pad 15000] [--nprobe 6]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base3.json"))
    ap.add_argument("--anchor", default=os.path.join(OUTDIR, "vol_anchor5.json"))
    ap.add_argument("--vol", type=int, required=True)
    ap.add_argument("--pad", type=int, default=15000)
    ap.add_argument("--nprobe", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=20000)
    ap.add_argument("--den", default="min")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    t0 = time.time()
    verses = load_v98_verses(verbose=False)
    vtexts = [T2S.convert(v[1]) for v in verses]
    VB, VL, vmap = build_codes(vtexts, -1)
    n_v = len(vtexts)
    print("1998 韵句 %d" % n_v, flush=True)

    d = json.load(open(a.base, encoding="utf-8"))
    rows = load_rows(d["pages"])
    M = len(rows)
    rtexts = [T2S.convert(r[0]) for r in rows]
    RB, RL, _ = build_codes(rtexts, -1, vmap)
    print("誊印行 %d" % M, flush=True)

    anch = json.load(open(a.anchor, encoding="utf-8"))
    vols = []
    for f, info in anch.items():
        if "附册" in f:
            continue
        m = re.match(r"^(\d+)_", f)
        vols.append((int(m.group(1)), info["r0"], info["r1"], info["v"], info.get("row", info["r0"])))
    vols.sort()
    tgt = [v for v in vols if v[0] == a.vol][0]
    num, r0, r1, av, arow = tgt
    print("册%d 行 %d..%d（%d 行）锚点 v=%d row=%d" % (num, r0, r1, r1 - r0, av, arow),
          flush=True)

    lo = max(0, int(av) - a.pad)
    hi = min(n_v, int(av) + a.pad)

    # 探针行：均匀分布在册内
    probes = []
    for i in range(a.nprobe):
        rr = r0 + int((r1 - r0) * (i + 0.5) / a.nprobe)
        probes.append(rr)
    print("探针行 %s" % probes, flush=True)
    print("扫描韵句区间 [%d, %d)" % (lo, hi), flush=True)

    rows_kept = []
    for rr in probes:
        rb = RB[rr:rr + 1]
        rl = RL[rr:rr + 1]
        best = (-1.0, -1)
        tops = []
        for c0 in range(lo, hi, a.chunk):
            c1 = min(hi, c0 + a.chunk)
            vb = VB[c0:c1]
            vl = VL[c0:c1]
            S = sim_block(rb, vb, rl, vl, den_mode=a.den)
            j = int(np.argmax(S[0]))
            if float(S[0, j]) > best[0]:
                best = (float(S[0, j]), c0 + j)
            # 记录本块内的 top3（用于排查「曲牌重名」误配）
            k = min(3, S.shape[1])
            idx = np.argpartition(-S[0], k - 1)[:k]
            for t in idx:
                tops.append((float(S[0, t]), c0 + int(t)))
        tops.sort(key=lambda x: -x[0])
        rows_kept.append((rr, best[1], best[0]))
        print("  行 %6d → 最优 V%-7d 相似度 %.3f   (锚点偏移 %+d)"
              % (rr, best[1], best[0], best[1] - av), flush=True)
        print("        行文: %s" % rtexts[rr][:30], flush=True)
        seen = set()
        for sc, vi in tops[:4]:
            if vi in seen:
                continue
            seen.add(vi)
            print("        候选 V%-7d %.3f  %s" % (vi, sc, vtexts[vi][:30]), flush=True)

    # 线性拟合 行 → 真值韵句
    xs = np.array([p[0] for p in rows_kept], dtype=np.float64)
    ys = np.array([p[1] for p in rows_kept], dtype=np.float64)
    A = np.vstack([xs, np.ones(len(xs))]).T
    coef, *_ = np.linalg.lstsq(A, ys, rcond=None)
    print("\n拟合 真值v = %.4f * 行 + %.1f" % (coef[0], coef[1]))
    print("  → 册%d 册首(行%d) 预测真值 V%.0f；册末(行%d) 预测真值 V%.0f"
          % (num, r0, coef[0] * r0 + coef[1], r1, coef[0] * r1 + coef[1]))
    print("  → 锚点 v=%d；按拟合推算册首应为 V%.0f（差 %+.0f）"
          % (av, coef[0] * r0 + coef[1], coef[0] * r0 + coef[1] - av))
    print("  → 斜率 %.4f 韵句/行（全书口径 1.2384）" % coef[0])
    print("耗时 %.0fs" % (time.time() - t0))

    if a.out:
        json.dump({"vol": num, "r0": r0, "r1": r1, "anchor_v": av,
                   "probes": rows_kept, "slope": float(coef[0]),
                   "intercept": float(coef[1]),
                   "pred_v_at_r0": float(coef[0] * r0 + coef[1]),
                   "pred_v_at_r1": float(coef[0] * r1 + coef[1])},
                  open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
