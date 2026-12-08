# -*- coding: utf-8 -*-
"""《榴花梦》誊印影印本 ↔ 1998 排印本：**行级对角线投票对齐器 v6**。

v5/v4 的架构错误（已由 diag_lhm_char_dp.py 定位并实证）
------------------------------------------------------
  * v4「逐行贪心走查」：命中率只有 12.7%——每失手一次偏移就漂移。
  * v5「页内 7 字块 × 对角线投票」：得分只有 0.318。
  * 根因：**对齐单位选错了**。

实证结论（本脚本的依据）
------------------------
以 178 册第 84 页为例：
  * 该页 22 行、135 字，行长序列 [5,7,7,5,6,6,6,6,5,7,7,7,5,7,5,6,5,6,7,6,7,7]；
  * 1998 侧对应 22 个韵句（V675571..V675592）；
  * **行 ↔ 韵句严格 1:1**（不是 7 字块 ↔ 韵句 1:1）。
    块级切分反而错位：行内切出的碎片（如首行「联星在王音」，5 字）
    在 7 字格律下被切成 0.7 块，边界与韵句边界不对齐。

所以正确的对齐单位是**一整行**（= 原书一竖栏），
判定方式是**对角线投票**（行 i 投给韵句 p+i，全页聚合）。

v6 的设计
---------
1. **单位 = 行**：OCR 行（去版心/卷标）即一条竖栏，1 行 ↔ 1 韵句。
2. **投票 = 对角线**：对候选偏移 o，score(o) = Σ_i sim(line_i, verse_{p+o+i})，
   取 argmax。行级相似度用**字符多重集重合率**，分母取
   max(两行字数) 以同时惩罚「誊印缺字」与「1998 多字」。
3. **单调推进**：指针 p 只前进；一页 = 一段连续韵句。
4. **抗缺页**：某页投票得分低 → 在更宽窗口重试；仍失败 → 指针小幅前进，
   不阻塞后续。
5. **跨页连续**：页首行常是上一页的溢出（OCR 分栏切点），
   因此对每页允许**首行跳过**（从 o+1 起投票，取最优）。

输出：work/lhm_align_page/line_map6.npz
      row2v   : int32[n_rows]  每行对应的 1998 韵句下标（-1 未对齐）
      v2row   : int32[n_verses] 每韵句对应的行下标（-1）
      vconf   : float32[n_rows] 每行的对齐分数
      rowmeta : 每行的 (页下标, 册, 页号, 行在页内序号)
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
    """两侧共用同一张码表。返回 (codes (n,MAXL), lens, map)。"""
    n = len(seqs)
    MAXL = 7
    M = np.full((n, MAXL), sentinel, dtype=np.int32)
    Lg = np.zeros(n, dtype=np.int32)
    if mp is None:
        mp = {}
        for s in seqs:
            for ch in s[:MAXL]:
                if ch not in mp:
                    mp[ch] = len(mp)
        for i, s in enumerate(seqs):
            chs = list(s)[:MAXL]
            Lg[i] = len(chs)
            for j, c in enumerate(chs):
                M[i, j] = mp[c]
    else:
        for i, s in enumerate(seqs):
            chs = list(s)[:MAXL]
            Lg[i] = len(chs)
            for j, c in enumerate(chs):
                cc = mp.get(c)
                M[i, j] = sentinel if cc is None else cc
    return M, Lg, mp


def sim_block(VB, TB, lv, lt, denom="max"):
    """(b,7) x (m,7) -> (b,m) 相似度。

    denom="max"：分母 = max(len_a, len_b)，同时惩罚缺字与多字；
    denom="a"  ：分母 = len(a)（只看 a 的字在不在 b 里）。
    """
    p = np.arange(VB.shape[1])
    okv = (p[None, :] < lv[:, None])[:, None, :, None]
    okt = (p[None, :] < lt[:, None])[None, :, None, :]
    eq = (VB[:, None, :, None] == TB[None, :, None, :]) & okv & okt
    cnt = eq.sum(axis=(2, 3)).astype(np.float32)
    if denom == "max":
        cnt = np.minimum(cnt, np.maximum(lv[:, None], lt[None, :]).astype(np.float32))
        den = np.maximum(lv[:, None], 1).astype(np.float32)
    else:
        cnt = np.minimum(cnt, lv[:, None].astype(np.float32))
        den = np.maximum(lv[:, None], 1).astype(np.float32)
    return cnt / den


def diag_vote(S, skip_first=False):
    """对角线投票：score(o) = Σ_i S[i, o+i]。

    S: (nrows, nverses)。行 i 对应韵句 o+i。
    o 的取值范围 0 .. nverses-nrows。
    返回长度 = nverses 的数组（越界部分为 0）。
    """
    n, m = S.shape
    score = np.zeros(m, dtype=np.float32)
    start = 1 if (skip_first and n > 1) else 0
    for i in range(start, n):
        # S[i, o+i] 对 o=0..m-1-i 有定义
        score[:m - i] += S[i, i:]
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base2.json"))
    ap.add_argument("--win", type=int, default=80, help="指针邻域半径（韵句）")
    ap.add_argument("--min-rows", type=int, default=6)
    ap.add_argument("--thresh", type=float, default=0.40, help="页级平均分阈值")
    ap.add_argument("--out", default=OUTDIR)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dump", type=int, default=0)
    ap.add_argument("--start", type=int, default=-1, help="强制起点（-1 = 自动）")
    a = ap.parse_args()

    t0 = time.time()
    print("加载 ...", flush=True)
    verses = load_v98_verses(verbose=True)
    vtexts = [T2S.convert(v[1]) for v in verses]
    VB, VL, vmap = build_codes(vtexts, -1)
    n_v = len(vtexts)
    print("  1998 韵句 %d, 码表 %d 字 (%.0fs)" % (n_v, len(vmap), time.time() - t0), flush=True)

    d = json.load(open(a.base, encoding="utf-8"))
    pages = d["pages"]
    if a.limit:
        pages = pages[:a.limit]

    # ---- 摊平成全局行序列（行 = 一条竖栏）----
    rows = []          # (文本, 页下标, 页内序)
    page_rows = []     # 每页的行下标区间
    for pi, pg in enumerate(pages):
        s = len(rows)
        li = 0
        for t, k in zip(pg["u"], pg["k"]):
            if k != "t":
                continue
            h = "".join(HAN.findall(t))
            if len(h) < 3:
                continue
            rows.append((h, pi, li))
            li += 1
        page_rows.append((s, len(rows)))
    print("  页 %d, 行 %d" % (len(pages), len(rows)), flush=True)

    rtexts = [T2S.convert(r[0]) for r in rows]
    RB, RL, _ = build_codes(rtexts, -1, vmap)

    row2v = np.full(len(rows), -1, dtype=np.int32)
    v2row = np.full(n_v, -1, dtype=np.int32)
    vconf = np.full(len(rows), -1.0, dtype=np.float32)
    vol_anchor = {}

    # ---- 按册定位（见下） ----
    # 策略：按「册」分组，逐册做**全范围**对角投票定位该册首，
    #       再在册内单调推进。全范围扫描一册约 30s，186 册可接受。
    byf = collections.OrderedDict()
    for pi, pg in enumerate(pages):
        byf.setdefault(pg["f"], []).append(pi)

    print("按册定位 ...", flush=True)
    book_ptr = -1
    for fi, (f, pidx) in enumerate(byf.items()):
        # 该册第一页（跳过附册目录，它们在 1998 里无对应）
        first_ok = None
        for pi in pidx:
            s, e = page_rows[pi]
            if e - s >= a.min_rows:
                first_ok = pi
                break
        if first_ok is None:
            continue
        s, e = page_rows[first_ok]
        nr = e - s
        # 全范围对角投票
        best_v, best_o = -1e9, -1
        CH = 60000
        for lo in range(0, n_v - nr, CH):
            hi = min(lo + CH, n_v - nr)
            if hi <= lo:
                continue
            S = sim_block(RB[s:e], VB[lo:hi], RL[s:e], VL[lo:hi])
            sc = diag_vote(S)
            o = int(np.argmax(sc))
            if sc[o] > best_v:
                best_v, best_o = float(sc[o]), lo + o
        print("  册%3d/%d %-32s 首页%d 行%-3d -> V%-7d 投票%.2f"
              % (fi + 1, len(byf), f[:32], pages[first_ok]["p"], nr, best_o, best_v), flush=True)
        # 记录为该册的锚点
        vol_anchor[f] = best_o
    print("  册级锚点 %d 个" % len(vol_anchor), flush=True)

    # ---- 逐册、册内逐页推进 ----
    print("册内推进 ...", flush=True)
    n_hit = 0
    n_rows_hit = 0
    last_log = time.time()
    for f, pidx in byf.items():
        ptr = vol_anchor.get(f, -1)
        if ptr < 0:
            continue
        for pi in pidx:
            s, e = page_rows[pi]
            nr = e - s
            if nr < a.min_rows:
                continue
            lo = max(0, ptr - a.win)
            hi = min(n_v - nr, ptr + a.win + nr)
            if hi - lo < nr:
                continue
            S = sim_block(RB[s:e], VB[lo:hi], RL[s:e], VL[lo:hi])
            sc = diag_vote(S)
            # 页首行常是上一页的溢出/错切 → 试「跳过首行」的投票，取更优
            sc_skip = diag_vote(S, skip_first=True)
            o = int(np.argmax(sc))
            mean = float(sc[o]) / nr
            o2 = int(np.argmax(sc_skip))
            mean2 = float(sc_skip[o2]) / max(1, nr - 1)
            if mean2 > mean:
                # 用跳首行的版本：行 i (i>=1) 对应 verse[o2+i-1]
                shift = -1
                o = o2
                mean = mean2
            else:
                shift = 0
            if mean < a.thresh:
                # 宽窗重试
                lo2 = max(0, ptr - a.win * 5)
                hi2 = min(n_v - nr, ptr + a.win * 5 + nr)
                if hi2 > lo2:
                    S2 = sim_block(RB[s:e], VB[lo2:hi2], RL[s:e], VL[lo2:hi2])
                    sc2 = diag_vote(S2)
                    o2 = int(np.argmax(sc2))
                    m2 = float(sc2[o2]) / nr
                    if m2 > mean:
                        lo, hi, o, mean = lo2, hi2, o2, m2
            if mean >= a.thresh:
                v0 = lo + o
                for i in range(nr):
                    gi = s + i
                    if shift == -1 and i == 0:
                        vconf[gi] = -1.0      # 首行无法确定
                        continue
                    vv = v0 + i + shift
                    if 0 <= vv < n_v:
                        row2v[gi] = vv
                        v2row[vv] = gi
                    vconf[gi] = (float(S[i, o + i + shift]) if 0 <= o + i + shift < S.shape[1] else -1.0)
                n_hit += 1
                n_rows_hit += nr
                ptr = v0 + nr + shift
            else:
                ptr += max(1, nr // 3)
            if time.time() - last_log > 60:
                last_log = time.time()
                print("  册 %s 页%d 命中 %d 行%d 指针 V%d (%.0fs)"
                      % (f[:24], pages[pi]["p"], n_hit, n_rows_hit, ptr, time.time() - t0),
                      flush=True)

    os.makedirs(a.out, exist_ok=True)
    rowmeta = np.array([[r[1], r[2]] for r in rows], dtype=np.int32)
    np.savez_compressed(os.path.join(a.out, "line_map6.npz"),
                        row2v=row2v, v2row=v2row, vconf=vconf, rowmeta=rowmeta)
    print("命中 %d / %d 页（%.1f%%），对齐行 %d / %d（%.1f%%），覆盖韵句 %d / %d（%.1f%%），用时 %.0fs"
          % (n_hit, len(pages), 100.0 * n_hit / max(1, len(pages)),
             n_rows_hit, len(rows), 100.0 * n_rows_hit / max(1, len(rows)),
             int((v2row >= 0).sum()), n_v,
             100.0 * (v2row >= 0).sum() / max(1, n_v), time.time() - t0))

    if a.dump:
        print("\n--- 抽样 ---")
        shown = 0
        for pi in range(len(pages)):
            s, e = page_rows[pi]
            if e - s < a.min_rows or row2v[s] < 0:
                continue
            print("页%d %s p%s  行%d" % (pi, pages[pi]["f"][:26], pages[pi]["p"], e - s))
            for i in range(min(5, e - s)):
                gi = s + i
                vv = row2v[gi]
                print("   行%-2d %-10s -> V%-7d %.2f | %s"
                      % (i, rows[gi][0], vv, vconf[gi], vtexts[vv] if vv >= 0 else ""))
            shown += 1
            if shown >= a.dump:
                break


if __name__ == "__main__":
    main()
