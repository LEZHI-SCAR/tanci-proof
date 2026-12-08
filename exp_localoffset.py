# -*- coding: utf-8 -*-
"""实验：局部偏移轨迹法（local offset tracking）定位誊印列。

思路
----
句级 4-gram 信号太弱（誊印缺字 22%，一句话平均只剩 1.1 个 4-gram 命中），
所以改成**先定位、后细排**：

1. 用 **3-gram**（存活率约 0.47）在整册上做候选查找：
   对 1998 版的每个句 p，找出所有含相同 3-gram 的誊印列 t；
2. 同一体例下「列」与「句」一一对应，故 **偏移 t-p 在局部应几乎恒定**；
3. 在每个卷内以 40 句为窗做偏移直方图，取峰值 -> 得到偏移轨迹；
4. 轨迹插值 -> 每个句的列号预测。

评价：用「预测列的文本」与「句文本」的相似度（共享字符数 / 最大长度）。
"""
import os
import re
import sys
import json
import time
import argparse
import collections

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import lhm_align_sent as L


def sim(a, b):
    if not a or not b:
        return 0.0
    sa, sb = collections.Counter(a), collections.Counter(b)
    inter = sum((sa & sb).values())
    return inter / max(len(a), len(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vols", default="100,200")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--maxocc", type=int, default=800)
    ap.add_argument("--win", type=int, default=40)
    args = ap.parse_args()

    print("加载 ...")
    sents = L.load_v98_sentences()
    cols = L.load_teng_cols()
    mp = {}
    for s in sents:
        for ch in s[1]:
            mp.setdefault(ch, len(mp))
    for c in cols:
        for ch in c[0]:
            mp.setdefault(ch, len(mp))
    sc, so, _ = L.encode([s[1] for s in sents], mp)
    tc, to, _ = L.encode([c[0] for c in cols], mp)
    t0 = time.time()
    th = L.gram_hash_arr(tc, args.k)
    pos = np.arange(len(th), dtype=np.int64)
    towner = np.searchsorted(to, pos, side="right") - 1
    towner = np.clip(towner, 0, len(cols) - 1)
    keep = (to[towner + 1] - pos) >= args.k
    tidx = L.GramIndex(th[keep], towner[keep].astype(np.int32), args.maxocc)
    print("  T 侧 %d-gram 索引 %d 条（%.0fs）" % (args.k, len(th[keep]),
                                          time.time() - t0))

    vol_sents = collections.defaultdict(list)
    for i, s in enumerate(sents):
        vol_sents[s[0]].append(i)

    for v in [int(x) for x in args.vols.split(",") if x.strip()]:
        t1 = time.time()
        sidxs = vol_sents[v]
        ns = len(sidxs)
        # 每句的候选列
        cand = {}
        for p in sidxs:
            h = L.gram_hash_arr(sc[so[p]:so[p + 1]], args.k)
            if len(h) == 0:
                continue
            cs = set()
            for hh in h:
                c = tidx.lookup(hh)
                if len(c):
                    cs.update(c.tolist())
            if cs:
                cand[p] = cs
        # 窗口偏移直方图（bin=1，随后用邻域中位数细化）
        traj = []
        W = args.win
        for a in range(0, ns, W):
            b = min(ns, a + W)
            hist = collections.Counter()
            for p in sidxs[a:b]:
                for t in cand.get(p, ()):
                    hist[t - p] += 1
            if not hist:
                traj.append(None)
                continue
            peak, cnt = hist.most_common(1)[0]
            near = [o for o, c in hist.items() if abs(o - peak) <= 3]
            wts = [hist[o] for o in near]
            fine = int(round(sum(o * w for o, w in zip(near, wts)) / max(1, sum(wts))))
            traj.append((fine, cnt, peak))
        # 展开成逐句偏移
        offs = [None] * ns
        for wi, a in enumerate(range(0, ns, W)):
            b = min(ns, a + W)
            tp = traj[wi]
            for i in range(a, b):
                offs[i] = tp[0] if tp else None
        last = None
        for i in range(ns):
            if offs[i] is not None:
                last = offs[i]
            else:
                offs[i] = last
        nxt = None
        for i in range(ns - 1, -1, -1):
            if offs[i] is not None:
                nxt = offs[i]
            elif nxt is not None:
                offs[i] = nxt
        sims = []
        pred = []
        for i, p in enumerate(sidxs):
            if offs[i] is None:
                continue
            t = p + offs[i]
            if 0 <= t < len(cols):
                pred.append((t, p))
                sims.append(sim(cols[t][0], sents[p][1]))
        sims = np.array(sims) if sims else np.zeros(0)
        print("\n卷 %d：句 %d，候选覆盖 %d，轨迹点 %d，预测 %d"
              % (v, ns, len(cand), sum(1 for t in traj if t), len(pred)))
        if len(sims):
            print("  相似度：中位 %.3f  均值 %.3f  >=0.6 占比 %.1f%%  >=0.4 占比 %.1f%%"
                  % (np.median(sims), sims.mean(),
                     100 * (sims >= 0.6).mean(), 100 * (sims >= 0.4).mean()))
            print("  用时 %.1fs" % (time.time() - t1))
            for t, p in pred[:8]:
                print("    列[%d] %-8s <=> 句 %-8s sim=%.2f"
                      % (t, cols[t][0], sents[p][1], sim(cols[t][0], sents[p][1])))


if __name__ == "__main__":
    main()
