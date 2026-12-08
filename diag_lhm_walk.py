# -*- coding: utf-8 -*-
"""定位行级走查「掉线」的确切位置。

背景：600 句样本命中 80.5%，6000 句样本只有 16.1%。说明走查在某个
位置开始漂移，此后窗口再也兜不住。本脚本把走查的每一步都记录下来：

  * 每 100 句的命中数、偏移中位数、窗口内最高分
  * 第一次出现「连续 8 句全失」时，把该处 12 句韵文 + 对应 ±8 列的
    誊印原文全部打出来，人眼判断是「偏移漂移」还是「相似度不够」。

判据：
  * 若窗口内**根本没出现正确列**（正确列的内容与韵文明显同源但排不进
    ±W 窗口）→ 偏移漂移，需要更大的 w 或更快更新的先验；
  * 若正确列**在窗口内但分数不够** → 相似度定义问题（讹字/合并列）。
"""
import os
import sys
import time
import argparse
import collections

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import lhm_align_line as A
import lhm_align_sent as L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=6000)
    ap.add_argument("--w", type=int, default=5)
    ap.add_argument("--thresh", type=float, default=0.42)
    ap.add_argument("--start", type=int, default=-1)
    ap.add_argument("--dump", type=int, default=1)
    args = ap.parse_args()

    t0 = time.time()
    verses = A.load_v98_verses(verbose=True)
    cols = L.load_teng_cols()
    if args.limit:
        verses = verses[:args.limit]
    n_v, n_c = len(verses), len(cols)
    print("韵句 %d，誊印列 %d" % (n_v, n_c), flush=True)

    VM, VL, vmap = A.build_codes([x[1] for x in verses], -1)
    TM, TL, _ = A.build_codes([x[0] for x in cols], -2, vmap)
    print("编码完成 %d 字（%.0fs）" % (len(vmap), time.time() - t0), flush=True)

    # ---- 起点：取前 6 句的 top 候选 ----
    K = 6
    s0 = A.sim_block(VM[:K], TM[:80000], VL[:K], TL[:80000])
    cands = []
    for i in range(K):
        row = s0[i]
        idx = np.argpartition(-row, 8)[:8]
        idx = idx[np.argsort(-row[idx])]
        cands.extend([int(j) for j in idx])
    cands = sorted(set(cands))

    def walk(v_from, t_guess, kmax, log=False):
        prior = collections.deque(maxlen=31)
        used = collections.deque()
        used_set = set()
        prior.append(t_guess - v_from)
        hits = []
        v = v_from
        v_end = min(n_v, v_from + kmax)
        blk = 0
        while v < v_end:
            b0 = v
            b1 = min(v_end, v + 256)
            med = sorted(prior)[len(prior) // 2]
            lo = max(0, b0 + med - args.w - 12)
            hi = min(n_c, b1 + med + args.w + 12)
            if hi <= lo:
                v = b1
                continue
            S = A.sim_block(VM[b0:b1], TM[lo:hi], VL[b0:b1], TL[lo:hi])
            nhit = 0
            for i in range(b0, b1):
                base = i + sorted(prior)[len(prior) // 2]
                a = max(0, base - args.w - lo)
                b = min(S.shape[1], base + args.w + 1 - lo)
                if b <= a:
                    continue
                row = S[i - b0, a:b]
                k = int(np.argmax(row))
                sc = float(row[k])
                t = lo + a + k
                if sc >= args.thresh:
                    prior.append(t - i)
                    used.append(t)
                    used_set.add(t)
                    hits.append((i, t, sc))
                    nhit += 1
                if len(used) > 96:
                    used_set.discard(used.popleft())
            if log:
                blk += 1
                if blk % 4 == 0 or nhit < 8:
                    print("  句 %5d-%5d 命中 %3d/%3d  偏移中位 %6d  最佳分 %.2f"
                          % (b0, b1, nhit, b1 - b0, med,
                             float(S.max())), flush=True)
            v = b1
        return hits

    # 先用 40 句试走挑起点
    best = (-1, -1)
    for st in cands:
        h = walk(0, st, 40)
        sc = len(h) + sum(x[2] for x in h) * 0.1
        if sc > best[0]:
            best = (sc, st)
    start = args.start if args.start >= 0 else best[1]
    print("起点 T=%d（试走 %d 句命中 %d）" % (start, 40, best[0]), flush=True)

    hits = walk(0, start, n_v, log=True)
    print("总命中 %d / %d" % (len(hits), n_v), flush=True)

    # ---- 找出第一次连续失手 ----
    hitmap = {i: (t, s) for i, t, s in hits}
    streak = 0
    first_bad = -1
    for i in range(n_v):
        if i in hitmap:
            streak = 0
        else:
            streak += 1
            if streak >= 8:
                first_bad = i - streak + 1
                break
    print("\n第一次连续失手（8 句）起点：%d" % first_bad)
    if first_bad >= 0 and args.dump:
        lo = max(0, first_bad - 40)
        hi = min(n_v, first_bad + 40)
        for i in range(lo, hi):
            vtxt = verses[i][1]
            if i in hitmap:
                t, s = hitmap[i]
                print("  V%-6d [%.2f] %s   <- T%d  %s"
                      % (i, s, vtxt, t, cols[t][0]))
            else:
                # 打印窗口内分数最高的 3 个列
                base = hitmap.get(i - 1, (i, 0))[1]
                cand = []
                for tt in range(max(0, base - args.w), min(n_c, base + args.w + 1)):
                    cand.append((A.sim_block(VM[i:i + 1], TM[tt:tt + 1],
                                             VL[i:i + 1], TL[tt:tt + 1])[0, 0], tt))
                cand.sort(reverse=True)
                print("  V%-6d [ -- ] %s   ?? best=%s"
                      % (i, vtxt, ", ".join("T%d:%.2f(%s)" % (t, s2, cols[t][0][:9])
                                            for s2, t in cand[:3])))


if __name__ == "__main__":
    main()
