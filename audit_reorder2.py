# -*- coding: utf-8 -*-
"""窗口约束下的排序质量复测（比 audit_reorder.py 更贴近真实对齐场景）。

背景
----
audit_reorder.py 用**全局 argmax** 找最佳匹配：讹字多的块会被误捕到全书的
别处（V5887 / V231336 …），把单调率压低。真实对齐场景是**有窗口约束**的
（前一块的匹配位置给出先验），所以这里改用「局部窗口 argmax」复测。

做法
----
  1. 逐块贪心：第 i 块在 [prev-40, prev+120] 内找最佳匹配；
     窗口为空时回退到全局 argmax；
  2. 记录匹配分、块间距离、是否单调；
  3. 与旧序同批页对比。

输出指标
--------
  命中率   匹配分 >= 0.55 的块占比
  局部率   块落在「相对上一块在 [0, 4] 之内」的占比（正常弹词：相邻韵句距离 1~2）
  距离中位  相邻匹配块的 V 下标距离中位数（正确时应为 1~2）
  乱序率   距离 > 4 或 < 0 的块占比
"""
import config_paths as _cfg
import os
import re
import sys
import glob
import random
import json

import numpy as np
import opencc

sys.path.insert(0, _cfg.BASE)
from lhm_align_line import load_v98_verses

HAN = re.compile(r"[\u3400-\u9fff]")
NEW_DIR = os.path.join(_cfg.NEWBOOK, r"榴花梦-李桂玉\誊印全本_正序")
OLD_DIR = os.path.join(_cfg.NEWBOOK, r"榴花梦-李桂玉\誊印全本")
T2S = opencc.OpenCC("t2s")
PAGE_RE = re.compile(r"^=+\s*第\s*(\d+)\s*页\s*=+\s*$")
WIN_BACK = 40
WIN_FWD = 120


def split_pages(path):
    raw = open(path, encoding="utf-8", errors="replace").read()
    parts = re.split(r"^=+\s*第\s*(\d+)\s*页\s*=+\s*$", raw, flags=re.M)
    out = {}
    for i in range(1, len(parts), 2):
        out[int(parts[i])] = parts[i + 1]
    return out


def page_blocks(body):
    lines = []
    for ln in body.split("\n"):
        s = ln.strip()
        if not s or PAGE_RE.match(s) or "无识别文字" in s:
            continue
        h = "".join(HAN.findall(s))
        if len(h) >= 4:
            lines.append(h)
    blocks = []
    for li, h in enumerate(lines):
        for j in range(0, len(h), 7):
            seg = h[j:j + 7]
            if len(seg) >= 4:
                blocks.append((seg, li))
    return blocks


def build_codes(seqs, sentinel, mp=None):
    if mp is None:
        mp = {}
        nxt = 0
        for s in seqs:
            for ch in s:
                if ch not in mp:
                    mp[ch] = nxt
                    nxt += 1
    MAXL = 7
    B = np.full((len(seqs), MAXL), sentinel, dtype=np.int32)
    L = np.zeros(len(seqs), dtype=np.int32)
    for i, s in enumerate(seqs):
        chs = list(s)[:MAXL]
        L[i] = len(chs)
        for j, c in enumerate(chs):
            B[i, j] = mp.get(c, sentinel)
    return B, L, mp


def score_range(UB, UL, VB, VL, lo, hi):
    """对每个查询块，计算 [lo,hi) 区间的最佳匹配。"""
    M = UB.shape[0]
    p = np.arange(UB.shape[1])
    okv = (p[None, :] < UL[:, None])[:, None, :, None]
    TB = VB[lo:hi]
    okt = (p[None, :] < VL[lo:hi][:, None])[None, :, None, :]
    eq = (UB[:, None, :, None] == TB[None, :, None, :]) & okv & okt
    cnt = eq.sum(axis=(2, 3)).astype(np.float32)
    np.minimum(cnt, UL[:, None].astype(np.float32), out=cnt)
    S = cnt / np.maximum(UL[:, None].astype(np.float32), 1)
    j = np.argmax(S, axis=1)
    return lo + j, S[np.arange(M), j]


def global_best(UB, UL, VB, VL):
    M = UB.shape[0]
    best = np.zeros(M, dtype=np.int64)
    bsc = np.zeros(M, dtype=np.float32)
    p = np.arange(UB.shape[1])
    okv = (p[None, :] < UL[:, None])[:, None, :, None]
    for lo in range(0, VB.shape[0], 60000):
        hi = min(lo + 60000, VB.shape[0])
        okt = (p[None, :] < VL[lo:hi][:, None])[None, :, None, :]
        eq = (UB[:, None, :, None] == VB[lo:hi][None, :, None, :]) & okv & okt
        cnt = eq.sum(axis=(2, 3)).astype(np.float32)
        np.minimum(cnt, UL[:, None].astype(np.float32), out=cnt)
        S = cnt / np.maximum(UL[:, None].astype(np.float32), 1)
        j = np.argmax(S, axis=1)
        s = S[np.arange(M), j]
        upd = s > bsc
        best[upd] = lo + j[upd]
        bsc[upd] = s[upd]
    return best, bsc


def local_walk(UB, UL, VB, VL):
    """逐块局部窗口贪心。"""
    gb, gs = global_best(UB, UL, VB, VL)
    n = UB.shape[0]
    out = np.zeros(n, dtype=np.int64)
    osc = np.zeros(n, dtype=np.float32)
    prev = None
    for i in range(n):
        if prev is None:
            out[i], osc[i] = gb[i], gs[i]
        else:
            lo = max(0, prev - WIN_BACK)
            hi = min(VB.shape[0], prev + WIN_FWD)
            if hi - lo < 8:
                lo = max(0, prev - 8)
                hi = min(VB.shape[0], lo + 16)
            j, s = score_range(UB[i:i + 1], UL[i:i + 1], VB, VL, lo, hi)
            if s[0] >= 0.45:
                out[i], osc[i] = int(j[0]), float(s[0])
            else:
                out[i], osc[i] = gb[i], gs[i]
        prev = int(out[i])
    return out, osc


def main():
    nbooks = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20261030

    vs = load_v98_verses(verbose=True)
    vtexts = [T2S.convert(v[1]) for v in vs]
    VB, VL, mp = build_codes(vtexts, -1)
    print("1998 韵句 %d, 矩阵 %s" % (len(vtexts), VB.shape), flush=True)

    new_files = sorted(glob.glob(os.path.join(NEW_DIR, "*.txt")))
    old_map = {os.path.basename(p): p
               for p in glob.glob(os.path.join(OLD_DIR, "*RapidOCRver*.txt"))}
    rng = random.Random(seed)
    picks = rng.sample(range(len(new_files)), min(nbooks, len(new_files)))

    agg = {"old": [], "new": []}
    for fi in picks:
        nf = new_files[fi]
        of = old_map.get(os.path.basename(nf))
        if of is None:
            continue
        for tag, path in (("new", nf), ("old", of)):
            d = split_pages(path)
            if not d:
                continue
            pgs = sorted(d)
            pg = pgs[len(pgs) // 2]
            blocks = page_blocks(d[pg])
            if len(blocks) < 6:
                continue
            texts = [T2S.convert(b[0]) for b in blocks]
            UB, UL, _ = build_codes(texts, -1, mp)
            best, sc = local_walk(UB, UL, VB, VL)
            ok = sc >= 0.55
            idxs = best[ok]
            dists = np.diff(idxs) if len(idxs) > 1 else np.array([])
            local = float(np.mean((dists >= 0) & (dists <= 4))) if len(dists) else 0.0
            disorder = float(np.mean((dists < 0) | (dists > 4))) if len(dists) else 0.0
            rec = {"file": os.path.basename(nf), "page": pg,
                   "nblk": len(blocks), "hit": float(ok.mean()),
                   "local": local, "disorder": disorder,
                   "dmed": float(np.median(dists)) if len(dists) else -1}
            agg[tag].append(rec)
            if tag == "new":
                print("  %-30s p%-5d 块%-3d 命中%.2f 局部%.2f 乱序%.2f 距中位%.1f"
                      % (os.path.basename(nf)[:30], pg, len(blocks), ok.mean(),
                         local, disorder, rec["dmed"]), flush=True)

    print("\n========== 窗口约束复测 ==========")
    for tag in ("old", "new"):
        arr = agg[tag]
        if not arr:
            continue
        print("  %-4s 样本 %-3d  命中率 %.4f  局部率 %.4f  乱序率 %.4f  距中位 %.2f"
              % (tag, len(arr),
                 float(np.mean([a["hit"] for a in arr])),
                 float(np.mean([a["local"] for a in arr])),
                 float(np.mean([a["disorder"] for a in arr])),
                 float(np.mean([a["dmed"] for a in arr]))))
    with open(os.path.join(_cfg.BASE, r"work\reorder_audit2.json"),
              "w", encoding="utf-8") as f:
        json.dump(agg, f, ensure_ascii=False, indent=1)
    print("明细: work/reorder_audit2.json")


if __name__ == "__main__":
    main()
