# -*- coding: utf-8 -*-
"""**册内顺序解剖**：把某一册的「行 → 韵句 → 1998 卷」序列整条打出来。

用途
----
发现**册内**的装帧异常。已知三类：
  ① 册间错序（册66/册67 互换）—— §3.19
  ② 册内两卷颠倒（册77 = 卷154 → 卷153）—— 本脚本首次发现
  ③ 页序整体倒置 —— OCR 层面已修（§0.5 结论①）

本脚本对册内均匀取 N 个探针行，每个行在宽区间内取最优韵句，
再把该韵句映射回 1998 的卷号，打印成序列 —— 顺序异常一眼可见。

用法：
  python diag_lhm_volseq.py --vol 77 [--nprobe 24] [--pad 12000]
"""
import os
import re
import sys
import json
import bisect
import time
import argparse

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_dp import load_rows
from lhm_align_line import load_v98_verses
from lhm_align_row7 import build_codes, sim_block, T2S

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")


def load_vol_index():
    v98 = json.load(open(os.path.join(OUTDIR, "volmark_pairs.json"),
                          encoding="utf-8"))["v98"]
    st = {}
    for v, vn, lab in v98:
        st[vn] = min(st.get(vn, v), v)
    inv = sorted(st.items(), key=lambda x: x[1])
    starts = [x[1] for x in inv]
    vnums = [x[0] for x in inv]

    def vol_of(vi):
        i = bisect.bisect_right(starts, vi) - 1
        return vnums[i] if i >= 0 else 0
    return vol_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base3.json"))
    ap.add_argument("--anchor", default=os.path.join(OUTDIR, "vol_anchor8.json"))
    ap.add_argument("--vol", type=int, required=True)
    ap.add_argument("--nprobe", type=int, default=24)
    ap.add_argument("--pad", type=int, default=12000)
    ap.add_argument("--chunk", type=int, default=20000)
    ap.add_argument("--den", default="min")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    t0 = time.time()
    verses = load_v98_verses(verbose=False)
    vtexts = [T2S.convert(v[1]) for v in verses]
    VB, VL, vmap = build_codes(vtexts, -1)
    n_v = len(vtexts)
    vol_of = load_vol_index()

    d = json.load(open(a.base, encoding="utf-8"))
    rows = load_rows(d["pages"])
    rtexts = [T2S.convert(r[0]) for r in rows]
    RB, RL, _ = build_codes(rtexts, -1, vmap)
    print("1998 韵句 %d / 誊印行 %d" % (n_v, len(rows)), flush=True)

    anchors = json.load(open(a.anchor, encoding="utf-8"))
    tgt = None
    for f, info in anchors.items():
        if "附册" in f:
            continue
        if int(info.get("vol", -1)) == a.vol:
            tgt = info
            break
    r0, r1 = int(tgt["r0"]), int(tgt["r1"])
    Nr = r1 - r0
    center = int(round(tgt.get("pv0", tgt["v"])))
    print("册%d 行 %d..%d（%d 行）先验 V%d..V%d"
          % (a.vol, r0, r1, Nr, tgt.get("pv0", 0), tgt.get("pv1", 0)), flush=True)

    lo = max(0, center - a.pad)
    hi = min(n_v, center + a.pad)

    ps = []
    for j in range(a.nprobe):
        frac = (j + 0.5) / a.nprobe
        ps.append(r0 + int(Nr * frac))
    ps = sorted(set(ps))

    rb = RB[ps]
    rl = RL[ps]
    vb = VB[lo:hi]
    vl = VL[lo:hi]
    S = sim_block(rb, vb, rl, vl, den_mode=a.den)
    print("\n%-8s %-9s %-6s %-6s %-24s %s"
          % ("行", "最优韵句", "相似度", "卷号", "誊印行文", "1998 韵句"))
    seq = []
    for j, rr in enumerate(ps):
        k = int(np.argmax(S[j]))
        vi = lo + k
        sc = float(S[j, k])
        seq.append((rr, vi, sc, vol_of(vi)))
        print("%-8d V%-8d %-6.3f %-6d %-24s %s"
              % (rr, vi, sc, vol_of(vi), rtexts[rr][:22], vtexts[vi][:22]))

    good = [s for s in seq if s[2] >= 0.55]
    print("\n高置信探针 %d / %d" % (len(good), len(seq)))
    if len(good) >= 3:
        vols = [s[3] for s in good]
        print("卷号序列: %s" % " ".join(str(v) for v in vols))
        dec = sum(1 for i in range(1, len(vols)) if vols[i] < vols[i - 1])
        print("卷号倒退次数: %d %s" % (dec, "← 册内装帧顺序异常！" if dec else "✓"))
        vs = [s[1] for s in good]
        print("韵句序列: %s" % " ".join(str(v) for v in vs))
        decv = sum(1 for i in range(1, len(vs)) if vs[i] <= vs[i - 1])
        print("韵句倒退次数: %d %s" % (decv, "← 册内装帧顺序异常！" if decv else "✓"))
    print("耗时 %.0fs" % (time.time() - t0))
    if a.out:
        json.dump({"vol": a.vol, "r0": r0, "r1": r1, "seq": seq},
                  open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
