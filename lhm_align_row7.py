# -*- coding: utf-8 -*-
"""《榴花梦》誊印影印本 ↔ 1998 排印本：**全局行级对角线投票对齐器 v7**。

v6 的发现与遗留问题
-------------------
v6（页级对角投票）在**页内**对齐质量很高（行级得分 0.86/1.00/0.43/0.57/0.83…），
但**页命中率只有 12%**。根因是**页边界处的系统性错位**：
OCR 的分栏切点落在两句之间，誊印侧每页的首行往往承载的是
**上一句的尾部 + 本句开头**（例：「妙不再韶光快恨」= V14035「妙龄不再韶光快」
+ 一字残留）。于是：
  * 页内从第 2 行起完全对齐；
  * 页首行错位；
  * 逐页推进时，每页都把指针推进 nr，跳首行后又推进错 1 → 累积漂移。

v7 的方案：**不再按页切分，全书行序列作为一条整体做对角线投票**
--------------------------------------------------------------------
  1. 把全书所有正文行摊平成一条序列 R[0..M)；
  2. 锚点：在全书范围内对「连续 K 行」的对角投票取全局最优（K=24 左右，
     足以保证唯一性），得到 R 的某个起点对应的 1998 韵句下标；
  3. 推进：以 **B 行**为一个块（不是页），每块做对角投票；
     块内允许「跳过首行」，并按最优方案更新指针；
  4. 落盘 row2v / v2row / vconf。

为什么块比页好：块边界可以自由落在行与行之间，
页边界的「半句错切」在块内被自然吸收，而块投票用**整块的对角和**做判定，
单个错切行只损失 1 行权重，不影响偏移判定。

输出：work/lhm_align_page/line_map7.npz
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

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")
T2S = opencc.OpenCC("t2s")
HAN = re.compile(r"[\u3400-\u9fff]")


def build_codes(seqs, sentinel, mp=None):
    n = len(seqs)
    M = np.full((n, 7), sentinel, dtype=np.int32)
    Lg = np.zeros(n, dtype=np.int32)
    if mp is None:
        mp = {}
        for s in seqs:
            for ch in s[:7]:
                if ch not in mp:
                    mp[ch] = len(mp)
        for i, s in enumerate(seqs):
            chs = list(s)[:7]
            Lg[i] = len(chs)
            for j, c in enumerate(chs):
                M[i, j] = mp[c]
    else:
        for i, s in enumerate(seqs):
            chs = list(s)[:7]
            Lg[i] = len(chs)
            for j, c in enumerate(chs):
                cc = mp.get(c)
                M[i, j] = sentinel if cc is None else cc
    return M, Lg, mp


def sim_block(VB, TB, lv, lt, den_mode="row"):
    """(b,7) x (m,7) -> (b,m) 相似度。

    cnt = 位置对命中数 Σ_{(i,j)} [VB[i]==TB[j] 且两侧该位有效]
    ⚠️ 上限必须取 **min(lv, lt)**：位置对计数在重复字时会超过行长度
       （例：行"一一二三四" 对 韵句"一一二三四五" → 2×2+1+1+1 = 7 > 5），
       取 max 会让短行拿到 >1 的分数，凭虚抬高含重复字的行。
    分母：
      den_mode="row"   : 分母 = 行长（默认）。**真匹配的分数不随行长漂移**
                          （OCR 掉字的行与完整行都落在同一档），阈值最好分。
      den_mode="min"   : 分母 = min(行长, 韵句长) = 短边被长边包含的比例。
                          **合并列专用**：誊印一行挤两个韵句时行长达 14~15 字，
                          取行长会把真匹配稀释到 0.29 而被误判为噪声；
                          取 min 则真匹配回到 0.7~1.0。（实测册165 关键）
      den_mode="geo"   : 分母 = sqrt(行长×韵句长)，对称、但短行分数被压低
                          （lhm_page_align.sim_mat 用的就是这一档）。
      den_mode="max"   : 分母 = max(行长,韵句长)，同时惩罚两侧不等长。

    内存：按字符位循环累加，峰值只有 (b,m) float32。
    （早期版本直接构造 (b,m,7,7) bool 再 eq.sum(axis=(2,3))，
      b=24,m=60000 时峰值数百 MB → numpy ArrayMemoryError 崩在第 48 册。）
    """
    b = VB.shape[0]
    m = TB.shape[0]
    cnt = np.zeros((b, m), dtype=np.float32)
    for i in range(7):
        vi = VB[:, i]
        okv = lv > i
        for j in range(7):
            tj = TB[:, j]
            okt = lt > j
            # (b,1) == (1,m)
            cnt += ((vi[:, None] == tj[None, :]) & okv[:, None] & okt[None, :])
    cnt = np.minimum(cnt, np.minimum(lv[:, None], lt[None, :]).astype(np.float32))
    if den_mode == "geo":
        den = np.sqrt(np.maximum(lv[:, None], 1).astype(np.float32)
                      * np.maximum(lt[None, :], 1).astype(np.float32))
    elif den_mode == "max":
        den = np.maximum(lv[:, None], lt[None, :]).astype(np.float32)
    elif den_mode == "min":
        den = np.minimum(lv[:, None], lt[None, :]).astype(np.float32)
    else:
        den = np.maximum(lv[:, None], 1).astype(np.float32)
    return cnt / den


def diag_vote(S, skip=0):
    """score(o) = Σ_{i>=skip} S[i, o+i]。返回长度 m 的数组。"""
    n, m = S.shape
    score = np.zeros(m, dtype=np.float32)
    for i in range(skip, n):
        score[:m - i] += S[i, i:]
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base2.json"))
    ap.add_argument("--block", type=int, default=32, help="推进块行数")
    ap.add_argument("--win", type=int, default=80, help="指针邻域半径")
    ap.add_argument("--thresh", type=float, default=0.30, help="块级平均分阈值")
    ap.add_argument("--out", default=OUTDIR)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dump", type=int, default=0)
    ap.add_argument("--start", type=int, default=-1)
    ap.add_argument("--anchor-k", type=int, default=24)
    ap.add_argument("--no-anchor", action="store_true", help="忽略册级锚点文件")
    a = ap.parse_args()

    t0 = time.time()
    print("加载 ...", flush=True)
    verses = load_v98_verses(verbose=True)
    vtexts = [T2S.convert(v[1]) for v in verses]
    VB, VL, vmap = build_codes(vtexts, -1)
    n_v = len(vtexts)
    print("  1998 韵句 %d (%.0fs)" % (n_v, time.time() - t0), flush=True)

    d = json.load(open(a.base, encoding="utf-8"))
    pages = d["pages"]
    if a.limit:
        pages = pages[:a.limit]

    rows = []
    for pi, pg in enumerate(pages):
        for li, (t, k) in enumerate(zip(pg["u"], pg["k"])):
            if k != "t":
                continue
            h = "".join(HAN.findall(t))
            if len(h) < 3:
                continue
            rows.append((h, pi, li))
    rtexts = [T2S.convert(r[0]) for r in rows]
    RB, RL, _ = build_codes(rtexts, -1, vmap)
    M = len(rows)
    print("  页 %d, 行 %d" % (len(pages), M), flush=True)

    row2v = np.full(M, -1, dtype=np.int32)
    v2row = np.full(n_v, -1, dtype=np.int32)
    vconf = np.full(M, -1.0, dtype=np.float32)

    # ---- 锚点 ----
    # 优先用册级锚点（lhm_vol_anchor.py 产出）：按册在全书做对角投票，
    # 得到每册的锚点行与对应韵句位置，全书严格单调。
    anchors = {}
    apath = os.path.join(BASE, "work", "lhm_align_page", "vol_anchor.json")
    if os.path.exists(apath) and not a.no_anchor:
        anchors = json.load(open(apath, encoding="utf-8"))
        print("载入册级锚点 %d 个" % len(anchors), flush=True)

    if a.start >= 0:
        ptr = a.start
        anchor_rows = []
    elif anchors:
        # 以册锚点为「路标」，在锚点之间做局部推进
        anchor_rows = []
        for f, info in anchors.items():
            anchor_rows.append((int(info["row"]), int(info["v"]), f))
        anchor_rows.sort()
        print("  路标 %d 个：%s ... %s"
              % (len(anchor_rows), anchor_rows[0][:2], anchor_rows[-1][:2]), flush=True)
        ptr = anchor_rows[0][1] - anchor_rows[0][0]
    else:
        anchor_rows = []
        print("搜索锚点（K=%d 行）..." % a.anchor_k, flush=True)
        K = a.anchor_k
        best_v, best_o, best_probe = -1e9, -1, -1
        CH = 60000
        for probe in (M // 3, M // 2, M // 5, M // 7, 2 * M // 3):
            s = probe
            e = min(M, probe + K)
            if e - s < K:
                continue
            for lo in range(0, n_v - K, CH):
                hi = min(lo + CH, n_v - K)
                if hi <= lo:
                    continue
                S = sim_block(RB[s:e], VB[lo:hi], RL[s:e], VL[lo:hi])
                sc = diag_vote(S)
                o = int(np.argmax(sc))
                if sc[o] > best_v:
                    best_v, best_o, best_probe = float(sc[o]), lo + o, probe
            print("  探针行%d -> V%d 投票%.2f（当前最优 %.2f @V%d）"
                  % (probe, best_o, best_v, best_v, best_o), flush=True)
        ptr = best_o - best_probe
        print("  锚点：行%d 对应 V%d（投票 %.2f，均值 %.3f）"
              % (best_probe, best_o, best_v, best_v / K), flush=True)

    # ---- 分块推进 ----
    print("分块推进 ...", flush=True)
    n_hit = 0
    n_rows_hit = 0
    last_log = time.time()
    # 路标按行序排好，走到哪个路标就用哪个校正指针
    ai = 0
    n_anchor_used = 0
    gi = 0
    while gi < M:
        # ---- 路标校正 ----
        while ai < len(anchor_rows) and gi >= anchor_rows[ai][0]:
            _, vpos, fname = anchor_rows[ai]
            ptr = vpos - gi
            n_anchor_used += 1
            print("  路标 @行%d %s -> ptr=%d (V%d)" % (gi, fname[:26], ptr, vpos), flush=True)
            ai += 1
        e = min(M, gi + a.block)
        nb = e - gi
        if nb < 8:
            gi = e
            continue
        # 下一个路标之前，指针不许越过它（保持单调）
        hard_hi = n_v - nb
        if ai < len(anchor_rows):
            hard_hi = min(hard_hi, anchor_rows[ai][1] + a.win)
        lo = max(0, ptr - a.win)
        hi = min(hard_hi, ptr + a.win + nb)
        if hi - lo < nb:
            gi = e
            continue
        S = sim_block(RB[gi:e], VB[lo:hi], RL[gi:e], VL[lo:hi])
        sc = diag_vote(S)
        best = (float(sc.max()), int(np.argmax(sc)), 0)
        for sk in (1, 2):
            sc2 = diag_vote(S, skip=sk)
            v2 = float(sc2.max())
            if v2 / (nb - sk) > best[0] / (nb - best[2]):
                best = (v2, int(np.argmax(sc2)), sk)
        vs, o, sk = best
        mean = vs / max(1, nb - sk)
        if mean < a.thresh:
            lo2 = max(0, ptr - a.win * 6)
            hi2 = min(hard_hi, ptr + a.win * 6 + nb)
            if hi2 > lo2:
                S2 = sim_block(RB[gi:e], VB[lo2:hi2], RL[gi:e], VL[lo2:hi2])
                sc2 = diag_vote(S2)
                v2 = float(sc2.max())
                if v2 / nb > mean:
                    lo, hi, o, sk, vs = lo2, hi2, int(np.argmax(sc2)), 0, v2
                    mean = vs / nb
        if mean >= a.thresh:
            v0 = lo + o
            for i in range(nb):
                r = gi + i
                vv = v0 + i - sk
                if i < sk:
                    vconf[r] = -1.0
                    continue
                if 0 <= vv < n_v:
                    row2v[r] = vv
                    v2row[vv] = r
                j = o + i - sk
                vconf[r] = float(S[i, j]) if 0 <= j < S.shape[1] else -1.0
            n_hit += 1
            n_rows_hit += nb - sk
            ptr = v0 + nb - sk
        else:
            ptr += max(1, nb // 3)
        gi = e
        if time.time() - last_log > 60:
            last_log = time.time()
            print("  行 %d/%d  命中块 %d  对齐行 %d  指针 V%d  路标%d (%.0fs)"
                  % (gi, M, n_hit, n_rows_hit, ptr, n_anchor_used, time.time() - t0), flush=True)

    os.makedirs(a.out, exist_ok=True)
    rowmeta = np.array([[r[1], r[2]] for r in rows], dtype=np.int32)
    np.savez_compressed(os.path.join(a.out, "line_map7.npz"),
                        row2v=row2v, v2row=v2row, vconf=vconf, rowmeta=rowmeta)
    print("对齐行 %d / %d（%.1f%%），覆盖韵句 %d / %d（%.1f%%），用时 %.0fs"
          % (n_rows_hit, M, 100.0 * n_rows_hit / max(1, M),
             int((v2row >= 0).sum()), n_v,
             100.0 * (v2row >= 0).sum() / max(1, n_v), time.time() - t0))

    if a.dump:
        print("\n--- 抽样 ---")
        shown = 0
        for i in range(0, M, max(1, M // 40)):
            if row2v[i] < 0:
                continue
            vv = row2v[i]
            print("行%-6d %-12s -> V%-7d %.2f | %s"
                  % (i, rows[i][0][:12], vv, vconf[i], vtexts[vv]))
            shown += 1
            if shown >= a.dump:
                break


if __name__ == "__main__":
    main()
