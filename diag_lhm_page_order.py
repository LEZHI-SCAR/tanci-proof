# -*- coding: utf-8 -*-
"""单页细查：打印页内每行(及其 7 字块)的 1998 最佳匹配，判断残余误差来源。

用法： python diag_lhm_page_order.py <册名关键字> <页号> [--old]
"""
import os
import re
import sys
import glob

import numpy as np
import opencc

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_line import load_v98_verses

HAN = re.compile(r"[\u3400-\u9fff]")
NEW_DIR = r"D:\文稿夹\新书\榴花梦-李桂玉\誊印全本_正序"
OLD_DIR = r"D:\文稿夹\新书\榴花梦-李桂玉\誊印全本"
T2S = opencc.OpenCC("t2s")


def split_pages(path):
    raw = open(path, encoding="utf-8", errors="replace").read()
    parts = re.split(r"^=+\s*第\s*(\d+)\s*页\s*=+\s*$", raw, flags=re.M)
    out = {}
    for i in range(1, len(parts), 2):
        out[int(parts[i])] = parts[i + 1]
    return out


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


def best_match(UB, UL, VB, VL):
    M = UB.shape[0]
    best = np.zeros(M, dtype=np.int64)
    bsc = np.zeros(M, dtype=np.float32)
    p = np.arange(UB.shape[1])
    okv = (p[None, :] < UL[:, None])[:, None, :, None]
    for lo in range(0, VB.shape[0], 60000):
        hi = min(lo + 60000, VB.shape[0])
        TB = VB[lo:hi]
        okt = (p[None, :] < VL[lo:hi][:, None])[None, :, None, :]
        eq = (UB[:, None, :, None] == TB[None, :, None, :]) & okv & okt
        cnt = eq.sum(axis=(2, 3)).astype(np.float32)
        np.minimum(cnt, UL[:, None].astype(np.float32), out=cnt)
        S = cnt / np.maximum(UL[:, None].astype(np.float32), 1)
        j = np.argmax(S, axis=1)
        s = S[np.arange(M), j]
        upd = s > bsc
        best[upd] = lo + j[upd]
        bsc[upd] = s[upd]
    return best, bsc


def main():
    key = sys.argv[1]
    pg = int(sys.argv[2])
    use_old = "--old" in sys.argv

    vs = load_v98_verses(verbose=True)
    vtexts = [T2S.convert(v[1]) for v in vs]
    VB, VL, mp = build_codes(vtexts, -1)

    if use_old:
        path = glob.glob(os.path.join(OLD_DIR, "*%s*.txt" % key))[0]
    else:
        path = glob.glob(os.path.join(NEW_DIR, "*%s*.txt" % key))[0]
    d = split_pages(path)
    body = d[pg]
    print("文件:", os.path.basename(path), " 页:", pg)
    print("=" * 100)

    for li, ln in enumerate([x.strip() for x in body.split("\n")]):
        if not ln or ln.startswith("====="):
            continue
        h = "".join(HAN.findall(ln))
        if len(h) < 4:
            continue
        blocks = [h[j:j + 7] for j in range(0, len(h), 7)]
        blocks = [b for b in blocks if len(b) >= 4]
        if not blocks:
            continue
        texts = [T2S.convert(b) for b in blocks]
        UB, UL, _ = build_codes(texts, -1, mp)
        best, sc = best_match(UB, UL, VB, VL)
        print("\n行%-3d %s" % (li, ln[:40]))
        for b, bi, s in zip(blocks, best, sc):
            print("    块 %-9s -> V%-7d %.2f  | %s"
                  % (b, bi, s, vtexts[bi]))


if __name__ == "__main__":
    main()
