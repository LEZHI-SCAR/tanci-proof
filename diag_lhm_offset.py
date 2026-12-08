# -*- coding: utf-8 -*-
"""追踪真实偏移轨迹（宽窗版）。

走查在 1024~1280 句之间崩掉，偏移中位数冻结在 995。本脚本用**宽窗**
（默认 ±400 列）为每一句找最佳列，把真实偏移 t-i 画出来，看清：

  * 偏移是**缓慢漂移**（缺字累积）还是**突然跳变**（整页缺失）？
  * 跳变的幅度有多大？（决定窗口该开多大、要不要做重锚定）
  * 宽窗里的高分是**真匹配**还是**套话假匹配**？

用法：--from 1000 --to 1400 --wide 400
"""
import os
import sys
import time
import argparse

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import lhm_align_line as A
import lhm_align_sent as L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=3000)
    ap.add_argument("--from", dest="frm", type=int, default=1000)
    ap.add_argument("--to", dest="to", type=int, default=1400)
    ap.add_argument("--wide", type=int, default=400)
    ap.add_argument("--off", type=int, default=1010, help="预期偏移 t-i")
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()

    verses = A.load_v98_verses(verbose=True)
    cols = L.load_teng_cols()
    if args.limit:
        verses = verses[:args.limit]
    print("韵句 %d，列 %d" % (len(verses), len(cols)), flush=True)

    VM, VL, vmap = A.build_codes([x[1] for x in verses], -1)
    TM, TL, _ = A.build_codes([x[0] for x in cols], -2, vmap)
    print("编码完成（%.0fs）" % (time.time() - 0), flush=True)

    prev_off = args.off
    for i in range(args.frm, min(args.to, len(verses))):
        lo = max(0, i + prev_off - args.wide)
        hi = min(len(cols), i + prev_off + args.wide + 1)
        if hi <= lo:
            continue
        S = A.sim_block(VM[i:i + 1], TM[lo:hi], VL[i:i + 1], TL[lo:hi])[0]
        idx = np.argpartition(-S, args.top)[:args.top]
        idx = idx[np.argsort(-S[idx])]
        cands = [(float(S[j]), lo + int(j)) for j in idx]
        best_sc, best_t = cands[0]
        off = best_t - i
        mark = ""
        if best_sc >= 0.85:
            mark = "OK "
            prev_off = off
        print("V%-6d off=%-7d  %s  | %s"
              % (i, off, "  ".join("T%d:%.2f" % (t, s) for s, t in cands),
                 verses[i][1][:9]))
        if mark == "OK " and abs(off - prev_off) > 20:
            print("        ^ 跳变 %d" % (off - prev_off))
            prev_off = off
        if i - args.frm < 0:
            break
        # 仅用「很可能是真匹配」的候选更新先验
        if best_sc >= 0.85:
            prev_off = off


if __name__ == "__main__":
    main()
