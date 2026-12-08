# -*- coding: utf-8 -*-
"""《榴花梦》誊印 ↔ 1998：**稀疏行索引 + 全局对角投票锚点**。

思路
----
行↔韵句是 1:1（已由 diag_lhm_char_dp.py 实证），且 24 行连续窗口的
对角投票**锐度极高**（实测最优 15.85 / 次优 < 2）。

但「随便挑一个窗口去全书搜」会挑到**非韵文区**（目录、序、跋），
那里没有对应韵句，投票分数反而高（因为短行多、噪声大）→ 锚点错。

正确做法：**按册分组，在册内做全范围对角投票**。
每册的正文都是连续的韵文，一定能在全书找到唯一高锐度的锚点；
而且各册的锚点位置必须**单调递增**，可以互相校验。

输出：work/lhm_align_page/vol_anchor.json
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
from lhm_align_row7 import build_codes, sim_block, diag_vote, T2S, HAN

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUT = os.path.join(BASE, "work", "lhm_align_page", "vol_anchor.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base2.json"))
    ap.add_argument("--k", type=int, default=24, help="锚点窗口行数")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-vol", type=int, default=0)
    a = ap.parse_args()

    t0 = time.time()
    print("加载 ...", flush=True)
    verses = load_v98_verses(verbose=True)
    vtexts = [T2S.convert(v[1]) for v in verses]
    VB, VL, vmap = build_codes(vtexts, -1)
    n_v = len(vtexts)

    d = json.load(open(a.base, encoding="utf-8"))
    pages = d["pages"]
    if a.limit:
        pages = pages[:a.limit]

    rows = []
    rowpage = []
    for pi, pg in enumerate(pages):
        for li, (t, k) in enumerate(zip(pg["u"], pg["k"])):
            if k != "t":
                continue
            h = "".join(HAN.findall(t))
            if len(h) < 3:
                continue
            rows.append((h, pi, li))
            rowpage.append(pi)
    rtexts = [T2S.convert(r[0]) for r in rows]
    RB, RL, _ = build_codes(rtexts, -1, vmap)
    M = len(rows)
    print("  行 %d, 1998 韵句 %d" % (M, n_v), flush=True)

    # 册序：按「册号数字」排，附册单独归类（附册是校勘/目录，
    # 在 1998 里没有对应正文，不参与正文锚点链）
    def vol_key(f):
        m = re.match(r"^(\d+)_", f)
        n = int(m.group(1)) if m else 999
        is_aux = "附册" in f
        return (1 if is_aux else 0, n, f)

    byf = collections.OrderedDict()
    for f in sorted(byf.keys(), key=vol_key):
        pass
    byf = collections.OrderedDict()
    tmp = collections.OrderedDict()
    for pi, pg in enumerate(pages):
        tmp.setdefault(pg["f"], []).append(pi)
    for f in sorted(tmp.keys(), key=vol_key):
        byf[f] = tmp[f]

    anchors = {}
    CH = 20000
    prev_v = -1
    OUTP = a.out
    # 增量保存：每册写一次，避免中途崩溃丢失全部成果
    def flush():
        with open(OUTP, "w", encoding="utf-8") as f:
            json.dump(anchors, f, ensure_ascii=False, indent=1)

    if os.path.exists(OUTP):
        try:
            anchors = json.load(open(OUTP, encoding="utf-8"))
            print("  已有锚点 %d 个（续跑）" % len(anchors), flush=True)
            if anchors:
                prev_v = max(v["v"] for v in anchors.values())
        except Exception:
            anchors = {}

    for fi, (f, pidx) in enumerate(byf.items()):
        if a.max_vol and fi >= a.max_vol:
            break
        if "附册" in f:
            continue        # 附册无对应正文
        if f in anchors:
            continue        # 已算过
        # 该册的行区间
        gs = [i for i, p in enumerate(rowpage) if p in set(pidx)]
        if not gs:
            continue
        g0, g1 = gs[0], gs[-1] + 1
        if g1 - g0 < a.k:
            continue
        # 在册内取 3 个窗口，取全范围投票最高者
        best = (-1e9, -1, -1)
        for frac in (0.15, 0.5, 0.85):
            s = g0 + int((g1 - g0 - a.k) * frac)
            e = s + a.k
            for lo in range(0, n_v - a.k, CH):
                hi = min(lo + CH, n_v - a.k)
                if hi <= lo:
                    continue
                S = sim_block(RB[s:e], VB[lo:hi], RL[s:e], VL[lo:hi])
                sc = diag_vote(S)
                o = int(np.argmax(sc))
                if sc[o] > best[0]:
                    best = (float(sc[o]), lo + o, s)
                del S, sc
        sc_v, vpos, rpos = best
        # 单调校验：应比上一册靠后
        flag = ""
        if vpos <= prev_v:
            flag = "  ⚠ 非单调"
        anchors[f] = {"v": int(vpos), "row": int(rpos), "score": round(sc_v, 2)}
        prev_v = vpos
        flush()
        print("  册%3d/%d %-34s 行%-7d -> V%-7d 投票%.2f (均值%.3f)%s"
              % (fi + 1, len(byf), f[:34], rpos, vpos, sc_v, sc_v / a.k, flag), flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(anchors, f, ensure_ascii=False, indent=1)
    print("册级锚点 %d 个 -> %s（用时 %.0fs）" % (len(anchors), a.out, time.time() - t0))


if __name__ == "__main__":
    main()
