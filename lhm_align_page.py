# -*- coding: utf-8 -*-
"""《榴花梦》誊印影印本 ↔ 1998 排印本：**页级对角线投票对齐器 v5**。

为什么换架构（v5 的依据）
------------------------
v4（行级走查）在正序数据上只能命中 12.7%。诊断（diag_lhm_char_dp.py /
diag_lhm_page_order.py）给出了决定性证据：

  * 一页的 7 字块在 1998 中对应**一段连续韵句**（实测 V675571→V675582 严格连续）；
  * 逐块独立 argmax 会被**首块的噪声**带偏（全局 argmax 把首块扔到 V52180）；
  * 但**沿对角线聚合**证据（页内 20 个块同时投同一个偏移）就非常稳。

于是对齐单位从「行」升到「页」，判定方式从「逐块 argmax」换成
**对角线投票**：

    score(o) = Σ_i  sim(page_block_i, verse_{p+o+i})

o 取遍指针附近的窗口，最优 o 即该页在 1998 中的位置。
单调性由「指针只前进」的推进方式保证。

输出：work/lhm_align_page/page_map.npz
      page2v   : int32[n_pages]   每页对应的 1998 韵句起始下标（-1 = 未对齐）
      v2page   : int32[n_verses]  每韵句所属页（-1）
      vconf    : float32[n_pages]  该页的对齐置信度
      pages    : 页面元信息（册、页号、块数）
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
import opencc
from lhm_align_line import load_v98_verses

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")
T2S = opencc.OpenCC("t2s")
HAN = re.compile(r"[\u3400-\u9fff]")


def build_codes(seqs, sentinel, mp=None):
    """两侧共用同一张码表。返回 (codes (n,7), lens, map)。"""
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


def sim_block(VB, TB, lv, lt):
    """(b,7) x (m,7) -> (b,m) 多重集重合率，分母用 len(被查询方)。

    掩掉填充位：两侧哨兵不同（-1 / -2）以免短行虚假满分。
    """
    p = np.arange(VB.shape[1])
    okv = (p[None, :] < lv[:, None])[:, None, :, None]
    okt = (p[None, :] < lt[:, None])[None, :, None, :]
    eq = (VB[:, None, :, None] == TB[None, :, None, :]) & okv & okt
    cnt = eq.sum(axis=(2, 3)).astype(np.float32)
    np.minimum(cnt, lv[:, None].astype(np.float32), out=cnt)
    den = np.maximum(lv[:, None].astype(np.float32), 1)
    return cnt / den


def split_blocks(text, minlen=4):
    """按 7 字格律切块；尾部不足 4 字的残块丢弃。"""
    h = "".join(HAN.findall(text))
    out = []
    for j in range(0, len(h), 7):
        seg = h[j:j + 7]
        if len(seg) >= minlen:
            out.append(seg)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base2.json"))
    ap.add_argument("--win", type=int, default=60, help="指针邻域窗口半径")
    ap.add_argument("--min-blocks", type=int, default=6, help="少于这么多块不参与")
    ap.add_argument("--out", default=OUTDIR)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dump", type=int, default=0)
    a = ap.parse_args()

    t0 = time.time()
    print("加载 ...", flush=True)
    verses = load_v98_verses(verbose=True)
    vtexts = [T2S.convert(v[1]) for v in verses]
    VB, VL, vmap = build_codes(vtexts, -1)
    print("  1998 韵句 %d, 码表 %d 字 (%.0fs)" % (len(vtexts), len(vmap), time.time() - t0), flush=True)

    d = json.load(open(a.base, encoding="utf-8"))
    pages = d["pages"]
    if a.limit:
        pages = pages[:a.limit]

    # 每页的 7 字块
    page_blocks = []
    for pg in pages:
        bl = []
        for t, k in zip(pg["u"], pg["k"]):
            if k != "t":
                continue
            bl.extend(split_blocks(t))
        page_blocks.append(bl)
    print("  页 %d, 块总数 %d" % (len(pages), sum(len(b) for b in page_blocks)), flush=True)

    n_v = len(vtexts)
    page2v = np.full(len(pages), -1, dtype=np.int32)
    v2page = np.full(n_v, -1, dtype=np.int32)
    vconf = np.full(len(pages), -1.0, dtype=np.float32)

    # ---------- 全局起点搜索 ----------
    print("搜索全局起点 ...", flush=True)
    probe = None
    for bi, bl in enumerate(page_blocks):
        if len(bl) >= 8:
            probe = (bi, bl)
            break
    if probe is None:
        print("没有可用页")
        return
    bi, bl = probe
    texts = [T2S.convert(x) for x in bl]
    UB, UL, _ = build_codes(texts, -1, vmap)
    # 分块扫全书，取对角线投票的全局最优
    best_off = -1
    best_sc = -1e9
    CH = 40000
    nb = len(bl)
    for lo in range(0, n_v - nb, CH):
        hi = min(lo + CH, n_v - nb)
        if hi <= lo:
            continue
        S = sim_block(UB, VB[lo:hi], UL, VL[lo:hi])       # (nb, hi-lo)
        # 对角线投票：对每个偏移 o，Σ_i S[i, o+i]
        cs = np.cumsum(S, axis=0)                        # 累加到第 i 行
        diag = cs[np.arange(nb - 1), np.arange(nb - 1)]  # 无用占位
        # 直接算：对角和 = Σ_i S[i, o+i]
        # 用 shift 技巧：构造 (nb, hi-lo) 的对角和
        diag_sum = np.zeros(hi - lo, dtype=np.float32)
        for i in range(nb):
            diag_sum[:hi - lo - i] += S[i, :hi - lo - i]
        o = int(np.argmax(diag_sum))
        sc = float(diag_sum[o])
        if sc > best_sc:
            best_sc = sc
            best_off = lo + o
    print("  最佳起点 V%d（对角投票 %.1f）" % (best_off, best_sc), flush=True)

    # ---------- 逐页推进 ----------
    print("逐页推进 ...", flush=True)
    ptr = best_off
    n_hit = 0
    n_used = 0
    last_log = time.time()
    for pi, bl in enumerate(page_blocks):
        if len(bl) < a.min_blocks:
            continue
        texts = [T2S.convert(x) for x in bl]
        UB, UL, _ = build_codes(texts, -1, vmap)
        nb = len(bl)
        # 窗口：指针附近（允许前后各几十页）
        lo = max(0, ptr - a.win)
        hi = min(n_v - nb, ptr + a.win + nb)
        if hi - lo < nb:
            continue
        S = sim_block(UB, VB[lo:hi], UL, VL[lo:hi])
        diag = np.zeros(hi - lo, dtype=np.float32)
        for i in range(nb):
            diag[:hi - lo - i] += S[i, :hi - lo - i]
        o = int(np.argmax(diag))
        sc = float(diag[o]) / nb
        v0 = lo + o
        # 置信：块级平均相似度
        blocksc = [float(S[i, min(o + i, S.shape[1] - 1)]) for i in range(nb)]
        mean_b = sum(blocksc) / nb
        if sc >= 0.40:
            page2v[pi] = v0
            vconf[pi] = sc
            n_hit += 1
            for i in range(nb):
                vv = v0 + i
                if 0 <= vv < n_v:
                    v2page[vv] = pi
            ptr = v0 + nb          # 指针前进（单调）
            n_used += nb
        else:
            # 低分：尝试在更宽的窗口里找（可能是漏了一页）
            lo2 = max(0, ptr - a.win * 4)
            hi2 = min(n_v - nb, ptr + a.win * 4 + nb)
            if hi2 > lo2:
                S2 = sim_block(UB, VB[lo2:hi2], UL, VL[lo2:hi2])
                diag2 = np.zeros(hi2 - lo2, dtype=np.float32)
                for i in range(nb):
                    diag2[:hi2 - lo2 - i] += S2[i, :hi2 - lo2 - i]
                o2 = int(np.argmax(diag2))
                sc2 = float(diag2[o2]) / nb
                if sc2 >= 0.40:
                    v0 = lo2 + o2
                    page2v[pi] = v0
                    vconf[pi] = sc2
                    n_hit += 1
                    for i in range(nb):
                        vv = v0 + i
                        if 0 <= vv < n_v:
                            v2page[vv] = pi
                    ptr = v0 + nb
                    n_used += nb
                else:
                    ptr = ptr + max(1, nb // 3)   # 放弃但指针只小幅前进
        if (pi + 1) % 2000 == 0 and time.time() - last_log > 30:
            last_log = time.time()
            print("  页 %d/%d  命中 %d  指针 V%d  (%.0fs)"
                  % (pi + 1, len(pages), n_hit, ptr, time.time() - t0), flush=True)

    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "page_map.npz"),
                        page2v=page2v, v2page=v2page, vconf=vconf)
    print("命中 %d / %d 页（%.1f%%），覆盖韵句 %d / %d（%.1f%%），用时 %.0fs"
          % (n_hit, len(pages), 100.0 * n_hit / max(1, len(pages)),
             int((v2page >= 0).sum()), n_v,
             100.0 * (v2page >= 0).sum() / max(1, n_v), time.time() - t0))

    if a.dump:
        print("\n--- 前 %d 个命中页 ---" % a.dump)
        shown = 0
        for pi in range(len(pages)):
            if page2v[pi] < 0:
                continue
            bl = page_blocks[pi]
            v0 = int(page2v[pi])
            print("页%-6d %-30s 块%-3d -> V%d  conf %.2f" % (pi, pages[pi]["f"][:30], len(bl), v0, vconf[pi]))
            for i in range(min(4, len(bl))):
                print("      %-9s | %s" % (bl[i], vtexts[v0 + i] if v0 + i < n_v else ""))
            shown += 1
            if shown >= a.dump:
                break


if __name__ == "__main__":
    main()
