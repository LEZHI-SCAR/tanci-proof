# -*- coding: utf-8 -*-
"""几何探针：摸清「誊印行序列 ↔ 1998 韵句序列」的真实映射关系。

要回答三个问题：
  Q1  底稿 JSON 的页序是不是按书册自然序？（册16 锚点行261420 暗示不是）
  Q2  1998 韵句数 n_v 与 誊印行数 M 的比例是多少？（决定对角投票的"步长"假设对不对）
  Q3  同一册内两个窗口的锚点 (row, v) 之差 → 斜率 dv/drow 是多少？
      若 ≈1 说明行↔韵句全局 1:1；若明显 >1 说明 OCR 漏检导致韵句跑得更快。

输出：终端打印，不落盘（除 --dump 指定的 json）。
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
from lhm_align_line import load_v98_verses
from lhm_align_row7 import build_codes, sim_block, diag_vote, T2S, HAN

BASE = r"D:\Program Files\WorkBuddy\bshtmp"


def vol_key(f):
    m = re.match(r"^(\d+)_", f)
    n = int(m.group(1)) if m else 999
    is_aux = "附册" in f
    return (1 if is_aux else 0, n, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base2.json"))
    ap.add_argument("--k", type=int, default=24)
    ap.add_argument("--probes", default="1,2,3,16")
    ap.add_argument("--dump", default="")
    a = ap.parse_args()

    t0 = time.time()
    print("=== Q0 加载 ===", flush=True)
    verses = load_v98_verses(verbose=True)
    print("  韵句 %d (%.0fs)" % (len(verses), time.time() - t0), flush=True)
    n_v = len(verses)
    vtexts = [T2S.convert(v[1]) for v in verses]
    VB, VL, vmap = build_codes(vtexts, -1)
    print("  1998 韵句 %d (%.0fs)" % (n_v, time.time() - t0), flush=True)

    d = json.load(open(a.base, encoding="utf-8"))
    pages = d["pages"]
    print("  底稿页 %d" % len(pages), flush=True)

    # ---- Q1 页序 ----
    print("\n=== Q1 底稿页序 ===")
    fs = [pg["f"] for pg in pages]
    print("  前 24 页文件:", fs[:24])
    cnt = collections.Counter(fs)
    print("  文件总数 %d" % len(cnt))
    order = list(cnt.keys())
    print("  首现顺序前 30:", order[:30])
    print("  是否已按 vol_key 排序:", order == sorted(order, key=vol_key))
    print("  是否已按字符串排序:", order == sorted(order))
    # 每个文件的页数 / 首末页号
    pgs = collections.OrderedDict()
    for i, pg in enumerate(pages):
        pgs.setdefault(pg["f"], []).append(i)
    for f in order[:14]:
        v = pgs[f]
        print("    %-40s 页%3d  底稿页 %6d..%6d" % (f[:40], len(v), v[0], v[-1]))

    # ---- Q2 行序列 ----
    print("\n=== Q2 行序列 ===")
    rows = []
    rowpage = []
    for pi, pg in enumerate(pages):
        for li, (t, k) in enumerate(zip(pg["u"], pg["k"])):
            if k != "t":
                continue
            h = "".join(HAN.findall(t))
            if len(h) < 3:
                continue
            rows.append((h, pi, li))
            rowpage.append(pi)
    M = len(rows)
    print("  正文行 %d，1998 韵句 %d，n_v/M = %.4f（1.0 = 全局 1:1）"
          % (M, n_v, n_v / max(1, M)))

    # 每册行数
    print("\n  逐册行数（前 20 册，含行区间）：")
    rowcnt = collections.Counter()
    firstrow = {}
    lastrow = {}
    for i, r in enumerate(rows):
        f = pages[r[1]]["f"]
        rowcnt[f] += 1
        firstrow.setdefault(f, i)
        lastrow[f] = i
    for j, f in enumerate(sorted(cnt.keys(), key=vol_key)[:20]):
        print("    %2d %-40s 行%6d  行区间 %6d..%6d"
              % (j + 1, f[:40], rowcnt[f], firstrow[f], lastrow[f]))

    # ---- Q3 窗口锚点几何 ----
    print("\n=== Q3 册内窗口锚点（求斜率 dv/drow）===")
    rtexts = [T2S.convert(r[0]) for r in rows]
    RB, RL, _ = build_codes(rtexts, -1, vmap)
    print("  码表建好 (%.0fs)" % (time.time() - t0), flush=True)

    byf = collections.OrderedDict()
    tmp = collections.OrderedDict()
    for pi, pg in enumerate(pages):
        tmp.setdefault(pg["f"], []).append(pi)
    for f in sorted(tmp.keys(), key=vol_key):
        byf[f] = tmp[f]

    allprobes = {}
    for f, pidx in byf.items():
        if "附册" in f:
            continue
        pidx_set = set(pidx)
        gid = [i for i, p in enumerate(rowpage) if p in pidx_set]
        if not gid:
            continue
        allprobes[f] = (gid[0], gid[-1] + 1)

    want = [x for x in a.probes.split(",") if x.strip()]
    CH = 20000
    result = {}
    for wf in want:
        idx = int(wf) - 1
        cand = [f for f in byf.keys() if "附册" not in f]
        if idx >= len(cand):
            continue
        f = cand[idx]
        g0, g1 = allprobes[f]
        print("\n  --- 册%s %s  行 %d..%d（%d 行） ---"
              % (wf, f[:40], g0, g1, g1 - g0))
        wins = []
        for frac in (0.15, 0.5, 0.85):
            s = g0 + int((g1 - g0 - a.k) * frac)
            e = s + a.k
            best = (-1e9, -1)
            t1 = time.time()
            for lo in range(0, n_v - a.k, CH):
                hi = min(lo + CH, n_v - a.k)
                if hi <= lo:
                    continue
                S = sim_block(RB[s:e], VB[lo:hi], RL[s:e], VL[lo:hi])
                sc = diag_vote(S)
                o = int(np.argmax(sc))
                if sc[o] > best[0]:
                    best = (float(sc[o]), lo + o)
                del S, sc
            wins.append((s, best[1], best[0]))
            print("      窗口行%-7d -> V%-8d 投票%6.2f (均值%.3f)  [%.0fs]"
                  % (s, best[1], best[0], best[0] / a.k, time.time() - t1))
        for i in range(len(wins) - 1):
            r1, v1, _ = wins[i]
            r2, v2, _ = wins[i + 1]
            if r2 != r1:
                print("      斜率 dv/drow = %.4f  (Δrow=%d, Δv=%d)"
                      % ((v2 - v1) / (r2 - r1), r2 - r1, v2 - v1))
        result[f] = wins

    print("\n=== 小结 ===")
    print("  n_v=%d  M=%d  n_v/M=%.4f" % (n_v, M, n_v / max(1, M)))
    for f, wins in result.items():
        rs = [w[0] for w in wins]
        vs = [w[1] for w in wins]
        if len(rs) > 1 and rs[-1] != rs[0]:
            print("  %s: 斜率 %.4f" % (f[:40], (vs[-1] - vs[0]) / (rs[-1] - rs[0])))

    if a.dump:
        with open(a.dump, "w", encoding="utf-8") as fp:
            json.dump({k: v for k, v in result.items()}, fp, ensure_ascii=False, indent=1)
        print("  -> %s" % a.dump)
    print("  总用时 %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
