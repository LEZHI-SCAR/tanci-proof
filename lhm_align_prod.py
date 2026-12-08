# -*- coding: utf-8 -*-
"""《榴花梦》誊印影印本 ↔ 1998 影印排印本：**字符级对齐**（生产版 v2）。

v2 相对 v1 的关键改动
---------------------
v1 用「偏移直方图的最高计数峰」直接决定窗口落点，结果 **20% 的卷跑飞**
（峰值落到书里另一处重复的套话上）。v2 改成：

    直方图只负责**产生候选**，真正拍板的是**字符级编辑距离**。

也就是说：对每个窗口，把直方图给出的前 N 个候选偏移**逐个真跑一遍
窗口级 Levenshtein**，用归一化命中率选最优。粗定位便宜但会骗人，
DP 贵但不会骗人 —— 让贵的那个做裁判。

四段式
------
1. **候选生成**：3-gram 倒排 → 每 40 句一个「列号 − 句号」偏移直方图。
   再叠加一个**全局鲁棒直线**给出的「按先验位置」候选，共约 20 个候选/窗口。
2. **DP 裁判**：每个候选跑一次窗口级字符级 Levenshtein
   （numpy 行向量化 + 前缀最大值消掉行内串行依赖），
   得分 = 1998 侧字符被**精确命中**的比例（cov）。
3. **单调修复**：卷↔列必须单调递增；越界窗口改选次优候选或丢弃。
4. **落盘**：vpos2t / tpos2v 均为**绝对**字符位。

输出：work/lhm_align_prod/vNNN.npz
      vpos2t : int32[v_hi-v_lo]  每个 1998 字符对应的誊印字符位（-1 = 未对上）
      tpos2v : int32[t_hi-t_lo]  每个誊印字符对应的 1998 字符位（-1 = 誊印多出）
      v_lo/v_hi/t_lo/t_hi : 绝对区间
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

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_prod")
CACHE_DIR = os.path.join(BASE, "work", "lhm_align_cache")


# ----------------------------------------------------------------- DP
def dp_align(v, t, match=2.0, sub=-1.0, gap=-1.0):
    """Levenshtein DP（numpy 行向量化 + 前缀最大值消掉行内串行依赖）。

    要点：行内水平转移 F[i][j] = F[i][j-1] + gap 会造成串行依赖，
    但 gap 为常数时可用前缀最大值并行求出：
        X[j] = F[i][j] - j*gap  ⇒  X[j] = max(X[j-1], cand[j] - j*gap)
    """
    n, m = len(v), len(t)
    NEG = np.float32(-1e18)
    F = np.full((n + 1, m + 1), NEG, dtype=np.float32)
    ptr = np.zeros((n + 1, m + 1), dtype=np.int8)
    F[0, 0] = 0.0
    if m:
        F[0, 1:] = np.arange(1, m + 1, dtype=np.float32) * gap
        ptr[0, 1:] = 2
    if n:
        F[1:, 0] = np.arange(1, n + 1, dtype=np.float32) * gap
        ptr[1:, 0] = 1
    if n and m:
        eq = (v[:, None] == t[None, :])
        sc = np.where(eq, match, sub).astype(np.float32)
        jj = np.arange(1, m + 1, dtype=np.float32)
        for i in range(1, n + 1):
            diag = F[i - 1, :-1] + sc[i - 1]
            up = F[i - 1, 1:] + gap
            cand = np.maximum(diag, up)
            X = np.maximum.accumulate(cand - jj * gap)
            best = (X + jj * gap).astype(np.float32)
            F[i, 1:] = best
            p = np.where(diag >= best, 0, np.where(up >= best, 1, 2))
            ptr[i, 1:] = p.astype(np.int8)
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ptr[i, j] == 0:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or ptr[i, j] == 1):
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs, float(F[n, m])


# ----------------------------------------------------------------- 工具
def robust_line(xs, ys, iters=6):
    """Theil-Sen 稳健直线 + 迭代最小二乘。返回 (alpha, beta)。"""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    n = len(xs)
    if n < 3:
        return 1.0, (float(ys[0] - xs[0]) if n else 0.0)
    rng = np.random.default_rng(12345)
    m = min(n, 1500)
    idx = rng.choice(n, m, replace=False)
    sx, sy = xs[idx], ys[idx]
    i = rng.integers(0, m, 120000)
    j = rng.integers(0, m, 120000)
    ok = sx[i] != sx[j]
    if ok.sum() < 10:
        return 1.0, 0.0
    slopes = (sy[j][ok] - sy[i][ok]) / (sx[j][ok] - sx[i][ok])
    alpha = float(np.median(slopes))
    beta = float(np.median(ys - alpha * xs))
    for _ in range(iters):
        r = ys - (alpha * xs + beta)
        s = np.median(np.abs(r - np.median(r))) * 1.4826 + 1.0
        inl = np.abs(r) <= max(3 * s, 500.0)
        if inl.sum() < 10:
            break
        A = np.vstack([xs[inl], np.ones(int(inl.sum()))]).T
        sol, *_ = np.linalg.lstsq(A, ys[inl], rcond=None)
        if not np.isfinite(sol[0]) or sol[0] <= 0:
            break
        alpha, beta = float(sol[0]), float(sol[1])
    return alpha, beta


# ----------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vols", default="1")
    ap.add_argument("--all", type=int, default=0)
    ap.add_argument("--min-match", type=float, default=0.45,
                    help="窗口被接受的最低命中率（1998 侧字符被精确命中的比例）")
    ap.add_argument("--topc", type=int, default=10,
                    help="每窗口按计数取前 N 个候选")
    ap.add_argument("--topp", type=int, default=10,
                    help="每窗口按『贴近全局先验』取前 N 个候选")
    ap.add_argument("--overlap", type=int, default=200,
                    help="允许窗口落点重叠的字数（margin 的余量）")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--maxocc", type=int, default=800)
    ap.add_argument("--win", type=int, default=40)
    ap.add_argument("--margin", type=int, default=12)
    ap.add_argument("--out", default=OUTDIR)
    ap.add_argument("--cache", type=int, default=1, help="复用候选缓存")
    ap.add_argument("--diag", type=int, default=0)
    ap.add_argument("--dump", action="store_true")
    args = ap.parse_args()

    print("加载 ...", flush=True)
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
    ncols = len(cols)
    print("  句 %d（%d 字），列 %d（%d 字）"
          % (len(sents), len(sc), len(cols), len(tc)), flush=True)

    t0 = time.time()
    th = L.gram_hash_arr(tc, args.k)
    pos = np.arange(len(th), dtype=np.int64)
    towner = np.searchsorted(to, pos, side="right") - 1
    towner = np.clip(towner, 0, ncols - 1)
    keep = (to[towner + 1] - pos) >= args.k
    tidx = L.GramIndex(th[keep], towner[keep].astype(np.int32), args.maxocc)
    print("  T 侧 %d-gram 索引 %d 条（%.0fs）"
          % (args.k, len(th[keep]), time.time() - t0), flush=True)

    vol_sents = collections.defaultdict(list)
    for i, s in enumerate(sents):
        vol_sents[s[0]].append(i)
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)

    vlist = (list(range(1, 361)) if args.all else
             [int(x) for x in args.vols.split(",") if x.strip()])

    # ============ 阶段 A：候选生成（带缓存） ============
    print("阶段 A：生成候选偏移（每窗一个「列号−句号」直方图）...", flush=True)
    t0 = time.time()
    cand_flat = {}
    cand_off = {}
    for v in vlist:
        sidxs = vol_sents[v]
        cpath = os.path.join(CACHE_DIR, "cand_v%03d.npz" % v)
        if args.cache and os.path.exists(cpath):
            z = np.load(cpath)
            cand_flat[v] = z["flat"]
            cand_off[v] = z["off"]
            continue
        flats = []
        off = np.zeros(len(sidxs) + 1, dtype=np.int64)
        for i, p in enumerate(sidxs):
            h = L.gram_hash_arr(sc[so[p]:so[p + 1]], args.k)
            cs = set()
            for hh in h:
                c = tidx.lookup(hh)
                if len(c):
                    cs.update(c.tolist())
            arr = np.array(sorted(cs), dtype=np.int32)
            flats.append(arr)
            off[i + 1] = off[i] + len(arr)
        flat = np.concatenate(flats) if flats else np.zeros(0, dtype=np.int32)
        cand_flat[v] = flat
        cand_off[v] = off
        np.savez_compressed(cpath, flat=flat, off=off)
    print("  完成（%.0fs）" % (time.time() - t0), flush=True)

    # 每卷的窗口直方图
    hist_store = {}
    for v in vlist:
        sidxs = vol_sents[v]
        flat, off = cand_flat[v], cand_off[v]
        W = args.win
        win_hist = []
        for a in range(0, len(sidxs), W):
            b = min(len(sidxs), a + W)
            hist = collections.Counter()
            for i in range(a, b):
                p = sidxs[i]
                for t in flat[off[i]:off[i + 1]]:
                    hist[int(t) - p] += 1
            win_hist.append((a, b, hist))
        hist_store[v] = win_hist

    # ============ 阶段 B：全局鲁棒直线（只做先验，不做裁判） ============
    pts = []
    for v in vlist:
        sidxs = vol_sents[v]
        best = None
        for (a, b, hist) in hist_store[v]:
            if not hist:
                continue
            peak, cnt = hist.most_common(1)[0]
            if best is None or cnt > best[1]:
                best = (sidxs[a] + peak, cnt)
        if best:
            pts.append((float(sidxs[0]), float(best[0])))
    alpha, beta = (0.0, 0.0)
    if len(pts) > 4:
        alpha, beta = robust_line([p[0] for p in pts], [p[1] for p in pts])
    print("  鲁棒直线: alpha=%.4f beta=%.0f（样本 %d 卷）"
          % (alpha, beta, len(pts)), flush=True)

    # ============ 阶段 C：DP 裁判 + 单调修复 ============
    print("阶段 C：DP 裁判（每个候选偏移真跑一次字符级编辑距离）...", flush=True)
    t0 = time.time()
    total_win = 0
    total_bad = 0
    cov_sum = 0.0
    global_last_t = -1          # 跨卷单调性
    for v in vlist:
        t1 = time.time()
        sidxs = vol_sents[v]
        ns = len(sidxs)
        nwin = len(hist_store[v])

        # ---- 4.1 每个窗口：收集候选 → DP 逐个打分 ----
        # cands[w] = [(cov, -tie, o, pairs, (v0,v1,t0i,t1i,tmin,tmax)), ...]
        cands = [[] for _ in range(nwin)]
        for wi, (a, b, hist) in enumerate(hist_store[v]):
            if not hist:
                continue
            p0 = sidxs[a]
            o_pred = ((alpha * p0 + beta) - p0) if alpha else None
            cand = [o for o, c in hist.most_common(args.topc)]
            if o_pred is not None:
                for o in sorted(hist.keys(),
                                key=lambda o: abs(o - o_pred))[:args.topp]:
                    if o not in cand:
                        cand.append(o)
            v0, v1 = so[p0], so[sidxs[b - 1] + 1]
            vv = sc[v0:v1]
            for o in cand:
                c0 = max(0, p0 + o - args.margin)
                c1 = min(ncols, sidxs[b - 1] + o + 1 + args.margin)
                if c1 <= c0:
                    continue
                t0i, t1i = int(to[c0]), int(to[c1])
                tt = tc[t0i:t1i]
                pairs, _ = dp_align(vv, tt)
                if not pairs:
                    continue
                # pairs 里的 ti 是 **tt 切片内**的相对下标
                same = sum(1 for vi, ti in pairs if vv[vi] == tt[ti])
                cov = same / max(1, len(vv))
                tie = abs(o - o_pred) if o_pred is not None else 0.0
                tis = [ti for _, ti in pairs]
                cands[wi].append((cov, -tie, o, pairs,
                                  (v0, v1, t0i, t1i, t0i + min(tis),
                                   t0i + max(tis))))

        # ---- 4.2 顺序走一遍，在单调约束下选最优候选 ----
        # 卷↔列必须单调递增：窗口 w 的实际落点不能早于窗口 w-1 的落点。
        # 越界时改选「不越界的次优候选」，实在没有就丢弃该窗口。
        vpos2t = np.full(len(sc), -1, dtype=np.int32)
        tpos2v = np.full(len(tc), -1, dtype=np.int32)
        nwin_ok = 0
        nwin_bad = 0
        covs = []
        last_t = global_last_t
        for wi in range(nwin):
            lst = cands[wi]
            if not lst:
                nwin_bad += 1
                continue
            lst.sort(key=lambda x: (x[0], x[1]), reverse=True)
            pick = None
            for it in lst:
                if it[0] < args.min_match:
                    break
                if it[4][5] >= last_t - args.overlap:
                    pick = it
                    break
            if pick is None:
                nwin_bad += 1
                continue
            cov, _tie, o, pairs, rng = pick
            v0, v1, t0i, t1i, tmin, tmax = rng
            for vi, ti in pairs:
                vpos2t[v0 + vi] = t0i + ti
                tpos2v[t0i + ti] = v0 + vi
            last_t = max(last_t, tmax)
            nwin_ok += 1
            covs.append(cov)
        global_last_t = last_t

        mt = np.flatnonzero(tpos2v >= 0)
        if len(mt) == 0:
            print("卷 %d：全部窗口未通过，跳过" % v, flush=True)
            continue
        brk = np.flatnonzero(np.diff(mt) > 5000)
        groups = np.split(mt, brk + 1)
        g = max(groups, key=len)
        t_lo = int(g.min())
        t_hi = int(g.max()) + 1
        v_lo = int(so[sidxs[0]])
        v_hi = int(so[sidxs[-1] + 1])
        np.savez_compressed(
            os.path.join(args.out, "v%03d.npz" % v),
            vpos2t=vpos2t[v_lo:v_hi], tpos2v=tpos2v[t_lo:t_hi],
            v_lo=np.int32(v_lo), v_hi=np.int32(v_hi),
            t_lo=np.int32(t_lo), t_hi=np.int32(t_hi),
            si0=np.int32(sidxs[0]), si1=np.int32(sidxs[-1] + 1),
            ncol=np.int32(ncols))
        cov = float((vpos2t[v_lo:v_hi] >= 0).sum()) / max(1, v_hi - v_lo)
        med = float(np.median(covs)) if covs else 0.0
        total_win += nwin_ok
        total_bad += nwin_bad
        cov_sum += med
        print("卷 %d：句 %d，窗口 %d（弃 %d），命中 %.1f%%，"
              "窗口命中中位 %.3f，落点 %d..%d，用时 %.1fs"
              % (v, ns, nwin_ok, nwin_bad, 100 * cov, med, t_lo, t_hi,
                 time.time() - t1), flush=True)

    print("合计：窗口 %d 通过 / %d 丢弃，平均命中中位 %.3f，用时 %.0fs"
          % (total_win, total_bad, cov_sum / max(1, len(vlist)),
             time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
