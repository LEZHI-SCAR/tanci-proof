# -*- coding: utf-8 -*-
"""《榴花梦》誊印影印本 ↔ 1998 影印排印本：**行级对齐 v4**。

v3 的问题（已在 `diag_lhm_walk.py` / `diag_lhm_offset.py` 定位）
------------------------------------------------------------
走查在第 1280 句处**整体卡死**：偏移中位数冻结在 995，再也回不来。
宽窗追踪证明真实偏移一直是稳的（~980），说明**先验被污染**，
而不是数据本身乱序。v3 的两个结构性缺陷：

  1. 先验只取「最近 31 次匹配」的中位数 —— 窗口太小，遇到突跳（整页缺失）
     就再也追不回来，而且一旦失手，中位数不再更新 → **死锁**。
  2. 相似度用 `max(len_v, len_t)` 归一，合并列（13~14 字 = 2 个韵句）
     得分只有 6/13=0.46，被判为不可信 → 一列只能配一句 → 偏移持续漂移。

v4 的对策
---------
1. **趋势预测代替纯中位数**：对最近 N 次匹配做 Theil-Sen 稳健直线拟合
   （中位数斜率 + 中位数截距），按外推到当前句。
   —— 誊印侧缺行率约 18%，偏移每句平均漂移约 -0.18，趋势项能提前补偿。
2. **只信高分匹配**：低分匹配不进入先验（防止讹字列污染）。
3. **失手可自愈**：滑动命中率跌破阈值 → 触发**重锚定**，
   在 ±400 列的宽窗里找高分候选，再用 24 句试走验证，选真锚点重置先验。
4. **一列可认领多句**：合并列（2~3 个韵句挤一列）允许被连续几句认领，
   相似度归一化改用 `len(韵句)`（"这句的字在不在列里"），
   不再用 max(len_v, len_t)，于是合并列得分 6/7=0.857 可正常认领。

输出：work/lhm_align_line2/line_map.npz
      col2v : int32[n_cols]   每个誊印列对应的 1998 韵句序号（-1 = 未校）
      v2col : int32[n_verses] 每个 1998 韵句对应的誊印列序号（-1 = 缺）
      vvol  : int32[n_verses] 每个韵句所属卷
      vconf : float32[n_verses] 该韵句的对齐分数（-1 = 未对齐）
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
from lhm_align_line import load_v98_verses

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_line2")


# ---------------------------------------------------------------- 相似度
def build_codes(seqs, sentinel, mp=None):
    """-> (code矩阵 (n, 7), 长度数组, 码表)

    mp 非空时**共用同一张码表**（否则两侧编码不可比）。
    """
    n = len(seqs)
    M = np.full((n, 7), sentinel, dtype=np.int32)
    Lg = np.zeros(n, dtype=np.int32)
    if mp is None:
        mp = {}
    for i, s in enumerate(seqs):
        Lg[i] = len(s)
        for j, ch in enumerate(s[:7]):
            c = mp.get(ch)
            if c is None:
                c = len(mp)
                mp[ch] = c
            M[i, j] = c
    return M, Lg, mp


def sim_block(VB, TB, lv, lt):
    """VB:(b,7) TB:(m,7) -> (b,m) 相似度。

    归一化用 **len(韵句)** 而不是 max(len_v, len_t)：
    誊印本 OCR 常把 2~3 个竖行**合并成一行**（13~14 字），
    这一列对应 2~3 个韵句。若用 max 归一，合并列得分只有 6/13=0.46，
    会被判成「不可信」丢掉；改成「韵句有多少字在列里出现」，
    合并列就能正确认领多个韵句。
    """
    eq = (VB[:, None, :, None] == TB[None, :, None, :])
    cnt = eq.sum(axis=(2, 3)).astype(np.float32)
    np.minimum(cnt, lv[:, None].astype(np.float32), out=cnt)
    den = np.maximum(lv[:, None], 1).astype(np.float32)
    return cnt / den


# ---------------------------------------------------------------- 稳健趋势
def theil_sen(xs, ys):
    """-> (斜率, 截距)：中位数斜率 + 中位数截距。抗离群点。"""
    n = len(xs)
    if n < 3:
        return 0.0, float(np.median(ys)) if n else 0.0
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[j] - xs[i]
            if dx == 0:
                continue
            slopes.append((ys[j] - ys[i]) / dx)
    if not slopes:
        return 0.0, float(np.median(ys))
    b = float(np.median(slopes))
    a = float(np.median(ys - b * xs))
    return b, a


class Predictor:
    """用最近的匹配记录预测「当前句对应的列偏移 t-i」。"""

    def __init__(self, win=96, minpts=12):
        self.win = win
        self.minpts = minpts
        self.pts = collections.deque(maxlen=win)   # (verse_idx, offset)
        self.last = None

    def add(self, i, off):
        self.pts.append((i, off))
        self.last = off

    def predict(self, i):
        if len(self.pts) < self.minpts:
            return self.last if self.last is not None else 0.0
        xs = np.array([p[0] for p in self.pts], dtype=np.float64)
        ys = np.array([p[1] for p in self.pts], dtype=np.float64)
        b, a = theil_sen(xs, ys)
        if not np.isfinite(b) or abs(b) > 0.5:      # 斜率异常就退回中位数
            return float(np.median(ys))
        return a + b * i

    def reset(self, i, off):
        self.pts.clear()
        self.last = off
        self.pts.append((i, off))


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=int, default=8, help="搜索窗口半径")
    ap.add_argument("--thresh", type=float, default=0.45, help="接受阈值")
    ap.add_argument("--hi", type=float, default=0.80, help="高置信阈值（进先验）")
    ap.add_argument("--block", type=int, default=256)
    ap.add_argument("--out", default=OUTDIR)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--boot", type=int, default=24, help="起点的候选个数")
    ap.add_argument("--bootk", type=int, default=40, help="起点试探的句数")
    ap.add_argument("--teng", default="", help="誊印列来源目录（默认用原 txt）")
    ap.add_argument("--anchor-window", type=int, default=400, help="重锚定搜索半径")
    ap.add_argument("--base", default="", help="底稿 JSON（默认正序底稿）")
    a = ap.parse_args()

    t0 = time.time()
    print("加载 ...", flush=True)
    verses = load_v98_verses(verbose=True)
    cols = L.load_teng_cols(a.base or None)
    if a.limit:
        verses = verses[:a.limit]
    n_v, n_c = len(verses), len(cols)
    print("  誊印列 %d，韵句 %d（%.0fs）" % (n_c, n_v, time.time() - t0), flush=True)

    VM, VL, vmap = build_codes([x[1] for x in verses], -1)
    TM, TL, _ = build_codes([x[0] for x in cols], -2, vmap)
    print("  编码表 %d 字，编码完成（%.0fs）" % (len(vmap), time.time() - t0), flush=True)

    col2v = np.full(n_c, -1, dtype=np.int32)
    v2col = np.full(n_v, -1, dtype=np.int32)
    vconf = np.full(n_v, -1.0, dtype=np.float32)

    # ---------------- 起点搜索 ----------------
    print("搜索起点 ...", flush=True)
    B, K = a.boot, a.bootk
    s0 = sim_block(VM[:K], TM[:60000], VL[:K], TL[:60000])
    cands = []
    for i in range(min(4, K)):
        row = s0[i]
        idx = np.argpartition(-row, B)[:B]
        idx = idx[np.argsort(-row[idx])]
        cands.extend([int(j) for j in idx])
    cands = sorted(set(cands))
    print("  候选起点 %d 个" % len(cands), flush=True)

    def walk(v_from, t_guess, kmax, collect=False, pred=None):
        """贪心走查。pred 传入时用 Predictor 预测偏移，否则用固定偏移。"""
        P = pred if pred is not None else Predictor()
        if not pred:
            P.add(v_from, t_guess - v_from)
        used = collections.deque()
        used_set = set()
        nacc, sc_sum = 0, 0.0
        v = v_from
        v_end = min(n_v, v_from + kmax)
        last_log = time.time()
        while v < v_end:
            b0 = v
            b1 = min(v_end, v + a.block)
            # --- 每块做一次趋势预测 ---
            preds = np.array([P.predict(i) for i in range(b0, b1)])
            lo = max(0, int(b0 + np.median(preds) - a.w - 12))
            hi = min(n_c, int(b1 + np.median(preds) + a.w + 12))
            if hi <= lo:
                v = b1
                continue
            S = sim_block(VM[b0:b1], TM[lo:hi], VL[b0:b1], TL[lo:hi])
            for i in range(b0, b1):
                p = P.predict(i)
                aa = int(max(0, i + p - a.w - lo))
                bb = int(min(S.shape[1], i + p + a.w + 1 - lo))
                if bb <= aa:
                    continue
                row = S[i - b0, aa:bb]
                k = int(np.argmax(row))
                sc = float(row[k])
                t = lo + aa + k
                if sc < a.thresh:
                    continue
                # 一列已被占用：只有「最近两列」允许复用（合并列场景）
                if t in used_set:
                    recent = [x for x in list(used)[-2:]]
                    if t not in recent:
                        alt = [(float(row[j]), lo + aa + j) for j in range(len(row))
                               if (lo + aa + j) not in used_set]
                        if not alt:
                            continue
                        alt.sort(reverse=True)
                        sc, t = alt[0]
                        if sc < a.thresh:
                            continue
                if collect:
                    col2v[t] = i
                    v2col[i] = t
                    vconf[i] = sc
                if sc >= a.hi:
                    P.add(i, t - i)
                used.append(t)
                used_set.add(t)
                if len(used) > 96:
                    used_set.discard(used.popleft())
                nacc += 1
                sc_sum += sc
            v = b1
            if collect and time.time() - last_log > 60:
                last_log = time.time()
                print("  句 %d/%d（命中 %d，用时 %.0fs）" % (v, n_v, nacc, time.time() - t0),
                      flush=True)
        return nacc, sc_sum

    best_start, best_score = None, -1.0
    for st in cands:
        nacc, sc_sum = walk(0, st, K)
        score = nacc + sc_sum * 0.1
        if score > best_score:
            best_score, best_start = score, st
    print("  最佳 T=%d（试走命中 %d 句）" % (best_start, walk(0, best_start, K)[0]), flush=True)

    # ---------------- 正式走查（带重锚定） ----------------
    print("正式走查 ...", flush=True)
    P = Predictor()
    P.add(0, best_start)
    used = collections.deque()
    used_set = set()
    nacc = 0
    sc_sum = 0.0
    v = 0
    last_log = time.time()
    winhit = collections.deque(maxlen=96)
    anchor_trials = 0
    while v < n_v:
        b0 = v
        b1 = min(n_v, v + a.block)
        preds = np.array([P.predict(i) for i in range(b0, b1)])
        med = float(np.median(preds))
        lo = max(0, int(b0 + med - a.w - 12))
        hi = min(n_c, int(b1 + med + a.w + 12))
        if hi <= lo:
            v = b1
            continue
        S = sim_block(VM[b0:b1], TM[lo:hi], VL[b0:b1], TL[lo:hi])
        for i in range(b0, b1):
            p = P.predict(i)
            aa = int(max(0, i + p - a.w - lo))
            bb = int(min(S.shape[1], i + p + a.w + 1 - lo))
            if bb <= aa:
                winhit.append(0)
                continue
            row = S[i - b0, aa:bb]
            k = int(np.argmax(row))
            sc = float(row[k])
            t = lo + aa + k
            ok = sc >= a.thresh
            if ok and t in used_set:
                recent = list(used)[-2:]
                if t not in recent:
                    alt = [(float(row[j]), lo + aa + j) for j in range(len(row))
                           if (lo + aa + j) not in used_set]
                    alt.sort(reverse=True)
                    if alt and alt[0][0] >= a.thresh:
                        sc, t = alt[0]
                    else:
                        ok = False
            if ok:
                col2v[t] = i
                v2col[i] = t
                vconf[i] = sc
                used.append(t)
                used_set.add(t)
                if len(used) > 96:
                    used_set.discard(used.popleft())
                if sc >= a.hi:
                    P.add(i, t - i)
                nacc += 1
                sc_sum += sc
                winhit.append(1)
            else:
                winhit.append(0)
        # ---------- 重锚定 ----------
        if len(winhit) >= 64 and sum(winhit) < 0.25 * len(winhit):
            anchor_trials += 1
            i0 = b1
            if i0 >= n_v:
                v = b1
                continue
            p = P.predict(i0)
            alo = max(0, min(n_c - 1, int(i0 + p - a.anchor_window)))
            ahi = max(alo + 1, min(n_c, int(i0 + p + a.anchor_window + 1)))
            if ahi > alo:
                SA = sim_block(VM[i0:i0 + 1], TM[alo:ahi], VL[i0:i0 + 1], TL[alo:ahi])[0]
                top = np.argpartition(-SA, 40)[:40]
                top = top[np.argsort(-SA[top])]
                bestt = -1
                bestsc = -1
                for jj in top:
                    if SA[jj] < 0.75:
                        continue
                    tt = alo + int(jj)
                    # 用 24 句试走验证这个锚点
                    hit, ssum = walk(i0, tt, 24)
                    if hit > bestsc:
                        bestsc, bestt = hit, tt
                if bestt >= 0 and bestsc >= 14:
                    print("  重锚定 @句%d -> T%d（试走命中 %d）" % (i0, bestt, bestsc), flush=True)
                    P.reset(i0, bestt - i0)
                    used_set.clear()
                    used.clear()
            winhit.clear()
        v = b1
        if time.time() - last_log > 60:
            last_log = time.time()
            print("  句 %d/%d（命中 %d，锚定 %d 次，用时 %.0fs）"
                  % (v, n_v, nacc, anchor_trials, time.time() - t0), flush=True)

    os.makedirs(a.out, exist_ok=True)
    vvol = np.array([x[0] for x in verses], dtype=np.int32)
    np.savez_compressed(os.path.join(a.out, "line_map.npz"),
                        col2v=col2v, v2col=v2col, vvol=vvol, vconf=vconf)
    print("命中 %d / %d 句（%.1f%%），列覆盖 %d / %d（%.1f%%），重锚定 %d 次，用时 %.0fs"
          % (nacc, n_v, 100.0 * nacc / max(1, n_v),
             int((col2v >= 0).sum()), n_c,
             100.0 * (col2v >= 0).sum() / max(1, n_c),
             anchor_trials, time.time() - t0))


if __name__ == "__main__":
    main()
