# -*- coding: utf-8 -*-
"""DP 对齐参数扫描：在若干册上比较 (den, thr, gapr) 组合。

判据（按优先级）：
  1. **匹配对相似度 p10** —— 越大越好（低分尾部 = 误配）
  2. **匹配率** —— 越大越好（别把真行漏掉）
  3. **p50** —— 真匹配的典型质量

覆盖两类册：
  * 普通册（如 16、60、120）—— 行多为单韵句
  * **合并列册**（如 165、168）—— 一行挤两个韵句，分母口径影响巨大
"""
import os
import re
import sys
import json
import time
import argparse

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_line import load_v98_verses
from lhm_align_row7 import build_codes, sim_block, T2S, HAN
from lhm_align_dp import dp_align, load_rows, sanitize_anchors, prior_curve

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base3.json"))
    ap.add_argument("--anchor", default=os.path.join(OUTDIR, "vol_anchor3.json"))
    ap.add_argument("--vols", default="16,60,120,165,168")
    ap.add_argument("--pad", type=int, default=2000)
    ap.add_argument("--slope", type=float, default=1.25)
    a = ap.parse_args()

    verses = load_v98_verses(verbose=True)
    vtexts = [T2S.convert(v[1]) for v in verses]
    VB, VL, vmap = build_codes(vtexts, -1)
    n_v = len(vtexts)
    d = json.load(open(a.base, encoding="utf-8"))
    pages = d["pages"]
    rows = load_rows(pages)
    rtexts = [T2S.convert(r[0]) for r in rows]
    RB, RL, _ = build_codes(rtexts, -1, vmap)
    anchors = json.load(open(a.anchor, encoding="utf-8"))
    vols = sorted(((v.get("r0", -1), v.get("r1", -1), f, v) for f, v in anchors.items()
                   if "附册" not in f), key=lambda x: x[0])
    cleaned, model = sanitize_anchors(vols)
    want = set(x.strip() for x in a.vols.split(","))
    sel = []
    for r0, r1, f, info in cleaned:
        m = re.match(r"^(\d+)_", f)
        if m and m.group(1) in want:
            sel.append((r0, r1, f, info))
    print("册数 %d，行 %d；本轮测 %d 册：%s"
          % (len(vols), len(rows), len(sel), [re.match(r'^(\d+)_', f).group(1)
                                             for r0, r1, f, i in sel]))

    grid = []
    for den in ("min", "row", "geo"):
        for thr in (0.26, 0.32, 0.38, 0.45):
            for gapr in (0.12, 0.20, 0.28):
                grid.append((den, thr, gapr))
    print("%-5s %-5s %-5s %8s %8s %8s %8s %7s" %
          ("den", "thr", "gapr", "匹配率", "p10", "p50", "p90", "用时"))
    res = []
    for den, thr, gapr in grid:
        t0 = time.time()
        rates, p10s, p50s, p90s = [], [], [], []
        for r0, r1, f, info in sel:
            Nr = r1 - r0
            pv0, pv1 = prior_curve(cleaned, r0, r1, a.slope)
            v_lo = max(0, int(round(pv0)) - a.pad)
            v_hi = min(n_v, max(v_lo + Nr, int(round(pv1)) + a.pad))
            S = sim_block(RB[r0:r1], VB[v_lo:v_hi], RL[r0:r1], VL[v_lo:v_hi], den)
            row2v, conf = dp_align(S, thr, gapr, 0.0)
            msk = row2v >= 0
            rates.append(msk.mean())
            if msk.any():
                c = conf[msk]
                p10s.append(np.percentile(c, 10))
                p50s.append(np.percentile(c, 50))
                p90s.append(np.percentile(c, 90))
            del S
        print("%-5s %-5.2f %-5.2f %7.1f%% %8.3f %8.3f %8.3f %6.0fs" %
              (den, thr, gapr, 100 * np.mean(rates), np.mean(p10s), np.mean(p50s),
               np.mean(p90s), time.time() - t0))
        res.append((np.mean(p10s), np.mean(rates), den, thr, gapr))
    res.sort(reverse=True)
    print("\n按 p10 排序（前 10）：")
    for p, r, den, thr, gapr in res[:10]:
        print("  den=%-5s thr=%.2f gapr=%.2f  p10=%.3f p50=%.3f  匹配率=%.1f%%"
              % (den, thr, gapr, p, 0, 100 * r))


if __name__ == "__main__":
    main()
