# -*- coding: utf-8 -*-
"""**册77 装帧异常解剖** —— 实测该册各行在 1998 侧的落点。

背景
----
`diag_lhm_volseq_all.py` 判定册77 是**册内倒序**（行递增而韵句号递减，回落 2,793），
但它是 6 册**实测锚点失败**者之一（`measured: false`，锚点由结构先验补）。
⇒ 需要独立验证：这个「倒序」是真的吗？还是册77 整个被装订到了别处？

方法
----
在**宽区间**（默认 V270,000..V305,000）上，对册77 的若干采样行
用 LCS 口径暴力求最佳匹配韵句，打印 (行号, 行文, 最佳韵句号, 韵句文, 相似度)。

读法
----
* 落点**单调递增**   ⇒ 不是倒序，是别的问题（窗口/密度）
* 落点**单调递减**   ⇒ 册内倒序属实
* 落点**聚成两团**   ⇒ 册被拆成两段，或装订到别处

跑法（环境 A）：
  D:/Python/Python314/python.exe diag_lhm_vol77.py
"""
import os
import sys
import json
import argparse

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_dp import load_rows
from lhm_align_line import load_v98_verses
from lhm_align_row7 import build_codes, T2S
from lhm_sim2 import sim_block_lcs

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base3.json"))
    ap.add_argument("--anchor", default=os.path.join(OUTDIR, "vol_anchor8.json"))
    ap.add_argument("--vol", type=int, default=77)
    ap.add_argument("--lo", type=int, default=270000)
    ap.add_argument("--hi", type=int, default=305000)
    ap.add_argument("--n", type=int, default=24, help="采样行数")
    ap.add_argument("--chunk", type=int, default=200, help="每批韵句数")
    a = ap.parse_args()

    verses = load_v98_verses(verbose=False)
    vtexts = [T2S.convert(v[1]) for v in verses]
    VB, VL, vmap = build_codes(vtexts, -1)
    n_codes = len(vmap)

    d = json.load(open(a.base, encoding="utf-8"))
    rows = load_rows(d["pages"])
    rtexts = [T2S.convert(r[0]) for r in rows]

    anch = json.load(open(a.anchor, encoding="utf-8"))
    info = [v for k, v in anch.items() if v.get("vol") == a.vol][0]
    r0, r1 = int(info["r0"]), int(info["r1"])
    Nr = r1 - r0
    print("册%d  行 %d..%d（%d 行）  锚点 v=%s  reversed=%s  measured=%s"
          % (a.vol, r0, r1, Nr, info.get("v"), info.get("reversed"),
             info.get("measured")))

    # 采样行：均匀取 n 行
    idx = np.linspace(r0, r1 - 1, a.n).astype(int)
    sel = sorted(set(int(x) for x in idx))
    RB = np.zeros((len(sel), 7), dtype=np.int32)
    RL = np.zeros(len(sel), dtype=np.int32)
    for k, ri in enumerate(sel):
        codes, lens, _ = build_codes([rtexts[ri]], -1, vmap)
        RB[k] = codes[0]
        RL[k] = lens[0]

    hits = []
    for lo in range(a.lo, a.hi, a.chunk):
        hi = min(a.hi, lo + a.chunk)
        S = sim_block_lcs(RB, VB[lo:hi], RL, VL[lo:hi], "min", W=0, n_codes=n_codes)
        j = S.argmax(axis=1)
        v = S.max(axis=1)
        for k in range(len(sel)):
            hits.append((sel[k], lo + int(j[k]), float(v[k])))

    # 对每行取全局最优
    best = {}
    for ri, v, s in hits:
        if ri not in best or s > best[ri][1]:
            best[ri] = (v, s)

    print("\n%-8s %-9s %-9s %-22s %s" % ("行号", "行文", "最佳韵句", "韵句文", "相似度"))
    prev_v = None
    seq = []
    for ri in sel:
        v, s = best[ri]
        seq.append(v)
        d_ = "" if prev_v is None else ("%+d" % (v - prev_v))
        prev_v = v
        print("%-8d %-9s V%-8d %-22s %.3f  Δ%s"
              % (ri, rtexts[ri][:9], v, vtexts[v][:22], s, d_))
        del d_

    seq = np.array(seq)
    dec = int((np.diff(seq) <= 0).sum())
    print("\n落点序列：首 V%d → 末 V%d   净变化 %+d   非递增步数 %d / %d"
          % (seq[0], seq[-1], seq[-1] - seq[0], dec, len(seq) - 1))
    print("落点范围 V%d .. V%d" % (seq.min(), seq.max()))
    # 分段：把序列切成连续递增的极大段
    segs = []
    s0 = 0
    for i in range(1, len(seq)):
        if seq[i] <= seq[i - 1]:
            segs.append((s0, i - 1))
            s0 = i
    segs.append((s0, len(seq) - 1))
    print("极大递增段数：%d" % len(segs))
    for s, e in segs:
        if e - s >= 1:
            print("   行[%4d..%4d] → V%7d..V%7d  (%d 采样点)"
                  % (sel[s], sel[e], seq[s], seq[e], e - s + 1))


if __name__ == "__main__":
    main()
