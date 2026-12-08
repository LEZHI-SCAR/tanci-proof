# -*- coding: utf-8 -*-
"""**册77 DP 失配解剖** —— 把该册 DP 实际选中的 (行 → 韵句) 逐段倒出。

要回答的问题
------------
册77 已被独立实测确认是**整册倒序**（落点 V292,032 → V288,453 严格递减），
反序送 DP 的方向也正确，但命中率只有 ~40%、判定中位 ~0.09 ⇒ 对齐结果几乎全错。
本脚本定位：**DP 到底选了什么**。

跑法（环境 A）：
  D:/Python/Python314/python.exe diag_lhm_dp77.py
"""
import os
import sys
import json
import argparse

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_dp import load_rows, dp_align
from lhm_align_line import load_v98_verses
from lhm_align_row7 import build_codes, T2S
from lhm_sim2 import sim_block_lcs
from lhm_align_dp9 import mark_mask, RE_VOLMARK

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base3.json"))
    ap.add_argument("--anchor", default=os.path.join(OUTDIR, "vol_anchor8.json"))
    ap.add_argument("--vol", type=int, default=77)
    ap.add_argument("--thr", type=float, default=0.32)
    ap.add_argument("--gapr", type=float, default=0.20)
    ap.add_argument("--sim", default="lcs")
    ap.add_argument("--nprint", type=int, default=40)
    a = ap.parse_args()

    verses = load_v98_verses(verbose=False)
    vtexts = [T2S.convert(v[1]) for v in verses]
    VB, VL, vmap = build_codes(vtexts, -1)
    is_volmark = np.array([bool(RE_VOLMARK.match(v[1].strip())) for v in verses])

    d = json.load(open(a.base, encoding="utf-8"))
    rows = load_rows(d["pages"])
    rtexts = [T2S.convert(r[0]) for r in rows]
    RB, RL, _ = build_codes(rtexts, -1, vmap)
    mmask = mark_mask(rows)

    anch = json.load(open(a.anchor, encoding="utf-8"))
    info = [v for k, v in anch.items() if v.get("vol") == a.vol][0]
    r0, r1 = int(info["r0"]), int(info["r1"])
    Nr = r1 - r0
    pv0, pv1 = float(info["pv0"]), float(info["pv1"])
    # 级联下界：内容顺序里排在它前面的册，其 pv1 最大值 +1
    allv = [(float(i["v"]), int(i["r0"]), int(i["r1"]), i.get("vol"))
            for k, i in anch.items() if "附册" not in k]
    allv.sort()
    floor = 0
    for v_, r0_, r1_, num_ in allv:
        if num_ == a.vol:
            break
        floor = max(floor, int(round(float(
            [i for k, i in anch.items() if i.get("vol") == num_][0]["pv1"]))) + 1)
    v_lo = max(int(round(pv0)) - 1500, floor)
    v_hi = min(len(vtexts), int(round(pv1)) + 400)
    v_hi = max(v_hi, min(len(vtexts), v_lo + int(round(Nr * 0.95))))

    print("册%d 行%d..%d（%d 行） 窗口 V%d..%d（%d 句）  pv0=%.0f pv1=%.0f 级联下界=%d"
          % (a.vol, r0, r1, Nr, v_lo, v_hi, v_hi - v_lo, pv0, pv1, floor))

    for mode, rr_list in (("正序", list(range(r0, r1))),
                          ("反序", list(range(r0, r1))[::-1])):
        rr = np.array(rr_list, dtype=np.int64)
        S = sim_block_lcs(RB[rr], VB[v_lo:v_hi], RL[rr], VL[v_lo:v_hi], "min",
                          W=0, n_codes=len(vmap))
        vm = is_volmark[v_lo:v_hi]
        if vm.any():
            S[:, vm] = 0.0
        mm = mmask[rr]
        if mm.any():
            S[mm, :] = 0.0
        r2v, conf = dp_align(S, a.thr, a.gapr, 0.0)
        matched = int((r2v >= 0).sum())
        js = np.where(r2v >= 0)[0]
        vs = v_lo + r2v[js]
        # 单调性（按 DP 的行序）
        viol = int((np.diff(vs) <= 0).sum())
        # 匹配段（连续匹配的行）
        segs = []
        st = None
        for k, i in enumerate(js):
            if st is None or i != js[k - 1] + 1:
                if st is not None:
                    segs.append((st, js[k - 1]))
                st = i
        if st is not None:
            segs.append((st, js[-1]))
        print("\n▎%s：匹配 %d/%d（%.1f%%）  单调违例 %d  匹配段数 %d"
              % (mode, matched, Nr, 100.0 * matched / Nr, viol, len(segs)))
        for s, e in segs[:12]:
            i0, i1 = int(js[s]), int(js[e])
            print("   段 行%s..%s（%d 行） → V%s..V%s"
                  % (rr[i0], rr[i1], i1 - i0 + 1,
                     v_lo + r2v[i0], v_lo + r2v[i1]))
        # 打印前 nprint 个匹配对
        print("   前 %d 个匹配对：" % min(a.nprint, len(js)))
        for k in range(min(a.nprint, len(js))):
            i = int(js[k])
            print("     行%-7s %-16s ↔ V%-7d %-16s conf=%.3f"
                  % (rr[i], rtexts[rr[i]][:16], v_lo + r2v[i], vtexts[v_lo + r2v[i]][:16],
                     conf[i]))
        del S


if __name__ == "__main__":
    main()
