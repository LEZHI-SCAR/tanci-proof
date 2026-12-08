# -*- coding: utf-8 -*-
"""《榴花梦》誊印影印本 ↔ 1998 影印排印本：**句级对齐**（卷内动态规划）。

为什么要句级而不是字级
----------------------
两个底本的 OCR 都很脏，但**脏法不同**：
  * 誊印影印本：全书 376.5 万字（原书自述 483.8 万字）—— **约 22% 的字丢了**，
    韵句列 7 字只剩 5~6 字；
  * 1998 影印排印本：478 万字，**丢字少**但有讹字，且带印刷标点。

所以「以 1998 为准补誊印的字」是可行的，但前提是**先把两个流对齐**。

对齐的两个层次
--------------
1. **锚链**（定位）：用一个 5 字窗口去撞对方：
   誊印缺字时，1998 的 5 字会变成对方的 4 字（中间掉一字）。
   因此用 **4-gram**（而非 3-gram）建倒排，并要求命中在对方**唯一**。
   再用「偏移直方图投票」取峰值 —— 同一卷内
   「1998 句号 − 誊印列号」应当是一个尖峰。
2. **卷内动态规划**（精排）：卷内用共享 4-gram 数打分，
   Needleman-Wunsch 行向量化（numpy），给出列↔句的一一对应。

输出：work/lhm_align_sent/vNNN.json  {col2sent: [[col, sent], ...]}
"""
import config_paths as _cfg
import os
import re
import sys
import json
import glob
import time
import argparse
import collections

import numpy as np
import opencc

BASE = _cfg.BASE
VOLS = os.path.join(BASE, "work", "lhm_v98_vols")
HAN = re.compile(r"[一-鿿]")
PUNCT = "，。？！：；、"
_t2s = opencc.OpenCC("t2s")

M1 = np.uint64(0x9E3779B97F4A7C15)
M2 = np.uint64(0xC2B2AE3D27D4EB4F)
M3 = np.uint64(0x165667B19E3779F9)
M4 = np.uint64(0x27D4EB2F165667C5)
M5 = np.uint64(0x85EBCA77C2B2AE63)


def gram_hash_arr(codes, k):
    """所有 k-gram 的 uint64 哈希（向量化）。"""
    n = len(codes)
    if n < k:
        return np.zeros(0, dtype=np.uint64)
    c = codes.astype(np.uint64)
    e = n - k + 1
    h = (c[0:e] * M1) ^ (c[1:e + 1] * M2) ^ (c[2:e + 2] * M3)
    if k >= 4:
        h ^= c[3:e + 3] * M4
    if k >= 5:
        h ^= c[4:e + 4] * M5
    h ^= (h >> np.uint64(29))
    h *= M2
    h ^= (h >> np.uint64(32))
    return h


class GramIndex(object):
    """k-gram 哈希 -> 拥有者位置（列号或句号）。"""

    def __init__(self, hashes, owners, maxocc=50):
        order = np.argsort(hashes, kind="stable")
        self.h = hashes[order]
        self.o = owners[order].astype(np.int32)
        self.maxocc = maxocc

    def lookup(self, hh):
        """单个哈希 -> 位置数组（超过 maxocc 视为不可用）。"""
        lo = np.searchsorted(self.h, hh, side="left")
        hi = np.searchsorted(self.h, hh, side="right")
        if hi - lo > self.maxocc or hi == lo:
            return np.zeros(0, dtype=np.int32)
        return self.o[lo:hi]

    def lookup_batch(self, hs):
        """-> (owners, 行号, 计数)。行号是 hs 里的下标。"""
        lo = np.searchsorted(self.h, hs, side="left")
        hi = np.searchsorted(self.h, hs, side="right")
        cnt = hi - lo
        idx_ok = np.flatnonzero((cnt > 0) & (cnt <= self.maxocc))
        if len(idx_ok) == 0:
            return np.zeros(0, np.int32), np.zeros(0, np.int64), cnt
        counts = cnt[idx_ok]
        starts = lo[idx_ok]
        total = int(counts.sum())
        newstarts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        gather = (np.repeat(starts, counts) +
                  (np.arange(total) - np.repeat(newstarts, counts)))
        return self.o[gather], np.repeat(idx_ok, counts), cnt


def load_v98_sentences():
    """-> [(vol, text_simp, punct, line_idx)]"""
    out = []
    vols = sorted(int(re.search(r"v(\d+)\.txt$", p).group(1))
                  for p in glob.glob(os.path.join(VOLS, "v*.txt")))
    for v in vols:
        raw = open(os.path.join(VOLS, "v%03d.txt" % v),
                   encoding="utf-8", errors="replace").read()
        for li, ln in enumerate(raw.split("\n")):
            buf = []
            for ch in ln:
                if HAN.match(ch):
                    buf.append(ch)
                elif ch in PUNCT:
                    if buf:
                        out.append((v, _t2s.convert("".join(buf)), ch, li))
                        buf = []
            if buf:
                out.append((v, _t2s.convert("".join(buf)), "", li))
    return out


def load_teng_cols(base_json=None):
    """-> [(text_simp, file, page, colidx, char_start, char_len)]

    base_json 可指定底稿 JSON；默认读**正序底稿**（lhm_teng_base2.json），
    因为旧底稿的竖栏顺序是错的（见 ocr_reorder.py 说明）。
    """
    if base_json is None:
        base_json = os.path.join(BASE, "work", "lhm_teng_base2.json")
        if not os.path.exists(base_json):
            base_json = os.path.join(BASE, "work", "lhm_teng_base.json")
    d = json.load(open(base_json, encoding="utf-8"))
    out = []
    start = 0
    for pg in d["pages"]:
        for ci, (t, k) in enumerate(zip(pg["u"], pg["k"])):
            if k != "t":
                continue
            h = "".join(HAN.findall(t))
            if not h:
                continue
            out.append((_t2s.convert(h), pg["f"], pg["p"], ci, start, len(h)))
            start += len(h)
    return out


def encode(seqs, mp=None):
    """-> (codes int32, offsets int64, code表)
    **两侧必须共用同一个 code 表**，否则哈希不可比。"""
    own = mp is None
    if own:
        mp = {}
    codes = []
    offs = [0]
    for s in seqs:
        for ch in s:
            i = mp.get(ch)
            if i is None:
                if not own:
                    i = -1
                else:
                    i = len(mp)
                    mp[ch] = i
            codes.append(i)
        offs.append(len(codes))
    return (np.array(codes, dtype=np.int32), np.array(offs, dtype=np.int64),
            mp)


def nw_align(score, gap=-0.6):
    """Needleman-Wunsch（最大化）。返回对角线配对 [(i, j, s)]。"""
    ni, nj = score.shape
    F = np.full((ni + 1, nj + 1), -1e18, dtype=np.float32)
    F[0, 0] = 0.0
    F[0, 1:] = np.arange(nj, dtype=np.float32) * gap
    F[1:, 0] = np.arange(ni, dtype=np.float32) * gap
    ptr = np.zeros((ni + 1, nj + 1), dtype=np.int8)
    ptr[0, 1:] = 2
    ptr[1:, 0] = 1
    for i in range(1, ni + 1):
        diag = F[i - 1, :-1] + score[i - 1]
        up = F[i - 1, 1:] + gap
        left = F[i, :-1] + gap
        best = np.maximum(diag, np.maximum(up, left))
        F[i, 1:] = best
        ptr[i, 1:] = np.where(diag >= best, 0,
                              np.where(up >= best, 1, 2)).astype(np.int8)
    pairs = []
    i, j = ni, nj
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ptr[i, j] == 0:
            pairs.append((i - 1, j - 1, float(score[i - 1, j - 1])))
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or ptr[i, j] == 1):
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vols", default="1")
    ap.add_argument("--maxocc", type=int, default=50)
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--out", default=os.path.join(BASE, "work", "lhm_align_sent"))
    args = ap.parse_args()

    t0 = time.time()
    print("加载 1998 版句子 ...")
    sents = load_v98_sentences()
    cols = load_teng_cols()
    print("  句 %d，列 %d（%.0fs）" % (len(sents), len(cols), time.time() - t0))

    mp = {}
    for s in sents:
        for ch in s[1]:
            mp.setdefault(ch, len(mp))
    for c in cols:
        for ch in c[0]:
            mp.setdefault(ch, len(mp))
    sc, so, _ = encode([s[1] for s in sents], mp)
    tc, to, _ = encode([c[0] for c in cols], mp)
    print("  码表 %d 字；句字符 %d，列字符 %d" % (len(mp), len(sc), len(tc)))

    t0 = time.time()
    s4 = gram_hash_arr(sc, 4)
    pos = np.arange(len(s4), dtype=np.int64)
    sowner = np.searchsorted(so, pos, side="right") - 1
    sowner = np.clip(sowner, 0, len(sents) - 1)
    keep = (so[sowner + 1] - pos) >= 4          # 不跨句边界的 4-gram
    s4, sowner = s4[keep], sowner[keep].astype(np.int32)
    t4 = gram_hash_arr(tc, 4)
    pos = np.arange(len(t4), dtype=np.int64)
    towner = np.searchsorted(to, pos, side="right") - 1
    towner = np.clip(towner, 0, len(cols) - 1)
    keep = (to[towner + 1] - pos) >= 4
    t4, towner = t4[keep], towner[keep].astype(np.int32)
    sidx = GramIndex(s4, sowner, args.maxocc)
    tidx = GramIndex(t4, towner, args.maxocc)
    print("  4-gram 索引建好：句侧 %d，列侧 %d（%.0fs）"
          % (len(s4), len(t4), time.time() - t0))

    vol_sents = collections.defaultdict(list)
    for i, s in enumerate(sents):
        vol_sents[s[0]].append(i)

    os.makedirs(args.out, exist_ok=True)
    for v in [int(x) for x in args.vols.split(",") if x.strip()]:
        t1 = time.time()
        sidxs = vol_sents[v]
        si0, si1 = sidxs[0], sidxs[-1] + 1
        ns = si1 - si0
        # ---------- 1. 锚链 + 偏移投票 ----------
        votes = collections.Counter()
        cand_by_sent = {}
        for p in sidxs:
            h = gram_hash_arr(sc[so[p]:so[p + 1]], 4)
            if len(h) == 0:
                continue
            cs = set()
            for hh in h:
                c = tidx.lookup(hh)
                if len(c):
                    cs.update(c.tolist())
            if cs:
                cand_by_sent[p] = cs
                for t in cs:
                    votes[(t - p) // 20] += 1
        if not votes:
            print("卷 %d：卷内无锚点" % v)
            continue
        peak, _ = votes.most_common(1)[0]
        off = peak * 20
        cands = [(t - p, p, t) for p, cs in cand_by_sent.items() for t in cs
                 if abs((t - p) - off) <= 60]
        if cands:
            vals = sorted(c[0] for c in cands)
            off = vals[len(vals) // 2]
        c0 = int(max(0, off + si0 - 40))
        c1 = int(min(len(cols), off + si1 + 40))
        nc = c1 - c0
        print("\n卷 %d：句 %d，列区间 [%d,%d)（偏移 %d，锚 %d）"
              % (v, ns, c0, c1, off, len(cands)))

        # ---------- 2. 打分（稀疏矩阵乘：共享 k-gram 数） ----------
        from scipy import sparse
        K = 4
        chash, crows, shash, srows = [], [], [], []
        for ci in range(c0, c1):
            for hh in gram_hash_arr(tc[to[ci]:to[ci + 1]], K):
                chash.append(hh)
                crows.append(ci - c0)
        for p in range(si0, si1):
            for hh in gram_hash_arr(sc[so[p]:so[p + 1]], K):
                shash.append(hh)
                srows.append(p - si0)
        chash = np.array(chash, dtype=np.uint64)
        shash = np.array(shash, dtype=np.uint64)
        u, inv = np.unique(np.concatenate([chash, shash]), return_inverse=True)
        ci_ = inv[:len(chash)]
        si_ = inv[len(chash):]
        A = sparse.csr_matrix(
            (np.ones(len(ci_), dtype=np.float32),
             (np.array(crows), ci_)), shape=(nc, len(u)))
        B = sparse.csr_matrix(
            (np.ones(len(si_), dtype=np.float32),
             (np.array(srows), si_)), shape=(ns, len(u)))
        score = (A @ B.T).toarray()
        # ---------- 3. DP ----------
        pairs = nw_align(score)
        good = [(i, j, s) for i, j, s in pairs if s >= 2]
        exact = sum(1 for i, j, s in good if cols[c0 + i][0] == sents[si0 + j][1])
        print("  配对 %d（score>=2 的 %d），文本完全相同 %d（%.1f%%）"
              % (len(pairs), len(good), exact,
                 100.0 * exact / max(1, len(good))))
        print("  用时 %.1fs" % (time.time() - t1))
        if args.dump and good:
            for i, j, s in good[:15]:
                print("    列[%2d] %-8s <=> 句[%s] %-8s  s=%d %s"
                      % (c0 + i, cols[c0 + i][0], sents[si0 + j][2] or "-",
                         sents[si0 + j][1], s,
                         "同" if cols[c0 + i][0] == sents[si0 + j][1] else "异"))
        rec = {"vol": v, "si0": si0, "c0": c0,
               "pairs": [[c0 + i, si0 + j, round(s, 2)] for i, j, s in good]}
        with open(os.path.join(args.out, "v%03d.json" % v), "w",
                  encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
