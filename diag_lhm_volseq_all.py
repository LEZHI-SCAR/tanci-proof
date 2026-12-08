# -*- coding: utf-8 -*-
"""**全册装帧顺序体检**：一次性扫描 180 册，找出册内顺序异常。

背景
----
册77 实测发现**册内两卷装订颠倒**（物理顺序 = 卷154 → 卷153，
行递增而韵句号递减），v11 的单调 DP 对此无能为力（命中率 36.8%）。
这类异常必须**全量排查**，不能只修遇到的册。

方法
----
对每册取 N 个探针行，每个行在宽区间内取最优韵句，
映射回 1998 的卷号 ⇒ 得到「行 → 卷」序列。
  * 序列单调递增 → 正常；
  * 序列中途回落 → **册内两卷（或两段）装帧颠倒**，
    回落点即为两段的分界。

输出：logs/lhm_volseq_all.json + 异常清单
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
from lhm_sim2 import sim_block_band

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
    ap.add_argument("--out", default=os.path.join(BASE, "logs", "lhm_volseq_all.json"))
    ap.add_argument("--nprobe", type=int, default=16)
    ap.add_argument("--pad", type=int, default=5000)
    ap.add_argument("--chunk", type=int, default=20000)
    ap.add_argument("--min-score", type=float, default=0.70)
    ap.add_argument("--rev-thresh", type=int, default=600, help="真倒序的回落阈值（韵句）")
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
    print("1998 韵句 %d / 誊印行 %d (%.0fs)" % (n_v, len(rows), time.time() - t0), flush=True)

    anchors = json.load(open(a.anchor, encoding="utf-8"))
    vols = []
    for f, info in anchors.items():
        if "附册" in f:
            continue
        vols.append((int(info["vol"]), f, info))
    vols.sort()

    out = {}
    for idx, (num, f, info) in enumerate(vols):
        r0, r1 = int(info["r0"]), int(info["r1"])
        Nr = r1 - r0
        if Nr < 100:
            continue
        center = int(round(info.get("pv0", info["v"])))
        lo = max(0, center - a.pad)
        hi = min(n_v, center + a.pad)
        ps = [r0 + int(Nr * (j + 0.5) / a.nprobe) for j in range(a.nprobe)]
        ps = sorted(set(ps))
        rb = RB[ps]; rl = RL[ps]
        vb = VB[lo:hi]; vl = VL[lo:hi]
        S = sim_block_band(rb, vb, rl, vl, den_mode="min", W=2)
        seq = []
        for j, rr in enumerate(ps):
            k = int(np.argmax(S[j]))
            seq.append((rr, lo + k, float(S[j, k]), vol_of(lo + k)))
        good = [s for s in seq if s[2] >= a.min_score]
        vols_seq = [s[3] for s in good]
        verse_seq = [s[1] for s in good]
        dec = sum(1 for i in range(1, len(vols_seq)) if vols_seq[i] < vols_seq[i - 1])
        # ★ 稳健判据：单探针落到邻卷会造成**假倒序**噪声
        #   （探针窗口 ±5000 跨卷界时，argmax 可能落在邻卷）。
        #   真倒序的特征是**持续回落**：卷序整体递减。
        #   ⇒ 取前 1/3 与后 1/3 的**韵句号中位数**比较。
        rev = None
        k = len(good) // 3
        if k >= 2 and len(good) >= 6:
            m1 = int(np.median([s[1] for s in good[:k]]))
            m3 = int(np.median([s[1] for s in good[-k:]]))
            if m3 < m1 - a.rev_thresh:
                rev = {"m_first": m1, "m_last": m3, "drop": m1 - m3,
                       "vol_first": vols_seq[:k], "vol_last": vols_seq[-k:]}
        out[num] = {"f": f, "r0": r0, "r1": r1, "seq": seq,
                    "vol_seq": vols_seq, "dec": dec,
                    "reversal": rev, "n_good": len(good)}
        flag = "  ★倒序" if rev else ("  (单点噪声)" if dec else "")
        if rev or idx % 20 == 0:
            print("  册%-4d 高置信 %2d/%2d  单点倒序 %d  %s%s"
                  % (num, len(good), len(ps), dec,
                     " ".join(map(str, vols_seq)), flag), flush=True)
        json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    bad = [(n, d["reversal"]) for n, d in sorted(out.items()) if d.get("reversal")]
    print("\n==== 册内顺序异常（稳健判据）：%d 册 ====" % len(bad))
    for n, rv in bad:
        print("  册%-4d 回落 %6d 韵句   首段卷 %s → 末段卷 %s"
              % (n, rv["drop"], rv["vol_first"], rv["vol_last"]))
    print("耗时 %.0fs -> %s" % (time.time() - t0, a.out))


if __name__ == "__main__":
    main()
