# -*- coding: utf-8 -*-
"""
卷级双版本标点对照（最终版）。

利用 map_volumes.py 建立的卷映射，在**卷内**做字符级 DP，
逐字比较晋江版与 1998 版的标点，产出：
  1. 整体一致率（金标准可靠性）
  2. 不一致明细（候选人工校对点）
  3. 一致区段（可直接作为「双版本互证金标准」评测集）
"""
import os
import re
import sys
import json
import glob
import argparse
import bisect
import collections

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"
LABELS = ["NONE", "，", "。", "？", "！"]
L2I = {c: i for i, c in enumerate(LABELS)}
RE_HAN = re.compile(r"[一-鿿]")
RE_PUNCT = re.compile(r"[，。！？]")

sys.path.insert(0, BASE)
from map_volumes import jj_volumes, v98_volumes, kg_index, hit_rate
from crosscheck_punct import align_segment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--min-rate", type=float, default=0.30)
    ap.add_argument("--max-seg", type=int, default=400)
    ap.add_argument("--out", default="work/lhm_vol_crosscheck.json")
    ap.add_argument("--dump-consistent", default="")
    args = ap.parse_args()
    K = args.K

    jj = jj_volumes()
    v98 = v98_volumes()
    a_full = "".join(v[2] for v in jj)
    a_lab_full = np.concatenate([v[3] for v in jj])
    spans = []
    pos = 0
    for v in jj:
        spans.append((v[0], pos, pos + len(v[2])))
        pos += len(v[2])
    a_idx = kg_index(a_full, K)
    print("晋江版 %d 卷 / %d 字；1998版 %d 卷"
          % (len(jj), len(a_full), len(v98)))

    # 卷映射：对每个 1998 卷，找最佳晋江卷
    jj_by_num = {v[0]: v for v in jj}
    pairs = []
    for (vno, name, txt, lab) in v98:
        probe = txt[:800]
        bestj, bestr = -1, 0.0
        for (jno, s0, s1) in spans:
            seg = a_full[s0:s1]
            r = hit_rate(probe, kg_index(seg, K), K)
            if r > bestr:
                bestr, bestj = r, jno
        if bestr >= args.min_rate:
            pairs.append((vno, bestj, bestr))
    print("卷映射成功 %d / %d（阈值 %.2f）" % (len(pairs), len(v98), args.min_rate))
    # 检查单调性
    seq = [(a, b) for a, b, _ in pairs]
    mono = sum(1 for i in range(1, len(seq)) if seq[i][1] > seq[i - 1][1])
    print("  卷号单调递增对 %d / %d" % (mono, max(0, len(seq) - 1)))

    # 在每对卷内做字符级对齐比较
    tot = collections.Counter()
    diffs = []
    consistent_chunks = []      # 两版完全一致的字符流
    all_aligned = []             # 全部对齐区：逐字符标注「一致/不一致」
    for (vno, jno, rate) in pairs:
        vt = [x for x in v98 if x[0] == vno]
        if not vt:
            continue
        _, _, b_txt, b_lab = vt[0]
        jt = jj_by_num.get(jno)
        if jt is None:
            continue
        a_txt, a_lab = jt[2], jt[3]
        # 粗定位：用 probe 找 b 在 a 中的起点
        a_idx_v = kg_index(a_txt, K)
        probe = b_txt[:400]
        bestc, bestr = -1, 0.0
        for i in range(0, max(1, len(probe) - K), 20):
            lst = a_idx_v.get(probe[i:i + K])
            if not lst:
                continue
            for c in lst[:5]:
                rr = hit_rate(b_txt[:min(len(b_txt), 1500)],
                              kg_index(a_txt[max(0, c - 200):c + 1800], K), K)
                if rr > bestr:
                    bestr, bestc = rr, c
        if bestc < 0:
            continue
        # 逐段 DP
        s = 0
        while s < len(b_txt):
            e = min(len(b_txt), s + args.max_seg)
            a0 = bestc + s
            a1 = bestc + e
            if a1 > len(a_txt):
                break
            ops = align_segment(a_txt[a0:a1], b_txt[s:e])
            cur_a, cur_b, cur_lab = [], [], []
            for ai, bj, op in ops:
                if op != "m":
                    continue
                av = int(a_lab[a0 + ai]) if a0 + ai < len(a_lab) else 0
                bv = int(b_lab[s + bj]) if s + bj < len(b_lab) else 0
                cur_a.append(a_txt[a0 + ai])
                cur_b.append(b_txt[s + bj])
                cur_lab.append((av, bv))
                if av != bv:
                    diffs.append({"v98_vol": vno, "jj_vol": jno,
                                  "char": b_txt[s + bj],
                                  "a": LABELS[av], "b": LABELS[bv],
                                  "ctx": b_txt[max(0, s + bj - 12):s + bj + 6]})
            # 一致区段：全部 av==bv 且长度够
            if cur_lab and len(cur_lab) >= 60:
                agree = sum(1 for x in cur_lab if x[0] == x[1])
                if agree == len(cur_lab):
                    consistent_chunks.append({
                        "v98_vol": vno, "jj_vol": jno,
                        "chars": "".join(cur_b),
                        "labels": np.array([x[1] for x in cur_lab],
                                           dtype=np.int64)})
            # 全部对齐区：标签 = 两版一致时取该值，否则 -100（评测时忽略）
            if cur_lab:
                seg_lab = np.array(
                    [x[1] if x[0] == x[1] else -100 for x in cur_lab],
                    dtype=np.int64)
                all_aligned.append({"chars": "".join(cur_b), "labels": seg_lab})
            for x in cur_lab:
                tot["aligned"] += 1
                if x[0] > 0:
                    tot["a_punct"] += 1
                if x[1] > 0:
                    tot["b_punct"] += 1
                if x[0] > 0 and x[1] > 0:
                    tot["both"] += 1
                    if x[0] == x[1]:
                        tot["same"] += 1
                elif x[0] > 0:
                    tot["only_a"] += 1
                elif x[1] > 0:
                    tot["only_b"] += 1
            s = e

    print("\n=== 汇总 ===")
    print("  对齐字符    %d" % tot["aligned"])
    print("  A版标点 %d / B版标点 %d" % (tot["a_punct"], tot["b_punct"]))
    print("  句界F1      %.4f" % (2 * tot["both"] /
                               max(1, tot["a_punct"] + tot["b_punct"])))
    print("  类型一致率  %.2f%%" % (100.0 * tot["same"] / max(1, tot["both"])))
    print("  仅A %d (%.2f%%)  仅B %d (%.2f%%)"
          % (tot["only_a"], 100.0 * tot["only_a"] / max(1, tot["a_punct"]),
             tot["only_b"], 100.0 * tot["only_b"] / max(1, tot["b_punct"])))
    print("  一致区段    %d 段，共 %d 字"
          % (len(consistent_chunks),
             sum(len(c["chars"]) for c in consistent_chunks)))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"agg": dict(tot), "diffs": diffs[:2000],
                   "n_diffs": len(diffs)}, f, ensure_ascii=False, indent=1)
    print("  -> %s" % args.out)

    if args.dump_consistent:
        # 双版本互证金标准：逐字符标记「两版一致」的位置，
        # 只有一致位置才计入评测，不一致位置标 -100（忽略）。
        # 这样能利用全部对齐区，而不必整段全同。
        chars, labs = [], []
        for c in all_aligned:
            chars.append(c["chars"])
            labs.append(c["labels"])
        allc = "".join(chars)
        alll = np.concatenate(labs) if labs else np.zeros(0, dtype=np.int64)
        out = args.dump_consistent
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez_compressed(out, chars=np.array(allc, dtype=object), y=alll)
        agree_n = int((alll >= 0).sum())
        print("  互证金标准 -> %s（%d 字，一致位 %d (%.1f%%)，标点 %d）"
              % (out, len(allc), agree_n,
                 100.0 * agree_n / max(1, len(allc)),
                 int((alll > 0).sum())))


if __name__ == "__main__":
    main()
