# -*- coding: utf-8 -*-
"""《榴花梦》誊印 ↔ 1998：**册级锚点 v3**（书序底稿 + 修内存 + 修性能）。

相对 lhm_vol_anchor.py 的三处修正
--------------------------------
1. **底稿换成书序**（`work/lhm_teng_base3.json`）。
   v2 底稿按文件名字符串序拼页，全书行序列是乱的 → 锚点链虽然册内有序，
   但册与册之间的行号完全对不上。
2. **内存**：崩溃点在旧 `sim_block` 的 `eq.sum(axis=(2,3))`（一次性展开
   `(24, 60000, 7, 7)`）。现在 `sim_block` 改成**按字符位循环累加**，
   峰值内存只有 `(b, m) float32`。
3. **性能**：`gs = [i for i,p in enumerate(rowpage) if p in set(pidx)]`
   把 `set(pidx)` 放在了循环体里 → 每册重建 55 万次集合。已提到循环外。

输出：work/lhm_align_page/vol_anchor3.json
  { 册名: {v, row, score, r0, r1, vol} }
  其中 r0/r1 是该册在**书序行序列**中的行区间，供 DP 对齐直接使用。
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
from lhm_align_row7 import build_codes, sim_block, diag_vote, T2S, HAN

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUT = os.path.join(BASE, "work", "lhm_align_page", "vol_anchor3.json")


def vol_key(f):
    m = re.match(r"^(\d+)_", f)
    n = int(m.group(1)) if m else 9999
    is_aux = "附册" in f
    return (1 if is_aux else 0, n, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base3.json"))
    ap.add_argument("--k", type=int, default=24, help="锚点窗口行数")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-vol", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=20000)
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

    # 行序列：**跳过附册**（校勘/目录/题词，1998 侧无对应正文）
    rows = []
    rowpage = []
    for pi, pg in enumerate(pages):
        if pg.get("aux"):
            continue
        for li, (t, k) in enumerate(zip(pg["u"], pg["k"])):
            if k != "t":
                continue
            h = "".join(HAN.findall(t))
            if len(h) < 3:
                continue
            rows.append((h, pi, li))
            rowpage.append(pi)
    rtexts = [T2S.convert(r[0]) for r in rows]
    RB, RL, _ = build_codes(rtexts, -1, vmap)
    M = len(rows)
    print("  正文行 %d（已剔除附册），1998 韵句 %d" % (M, n_v), flush=True)

    # 册 -> 页区间
    tmp = collections.OrderedDict()
    for pi, pg in enumerate(pages):
        tmp.setdefault(pg["f"], []).append(pi)
    byf = collections.OrderedDict()
    for f in sorted(tmp.keys(), key=vol_key):
        byf[f] = tmp[f]

    # 册 -> 行区间（一次扫完，不再逐册重建集合）
    first = {}
    last = {}
    for i, r in enumerate(rows):
        f = pages[r[1]]["f"]
        if f not in first:
            first[f] = i
        last[f] = i
    rowspan = {}
    for f in byf:
        rowspan[f] = [first[f], last[f] + 1] if f in first else None

    anchors = {}
    CH = a.chunk
    prev_v = -1
    OUTP = a.out
    os.makedirs(os.path.dirname(OUTP), exist_ok=True)

    def flush():
        with open(OUTP, "w", encoding="utf-8") as f:
            json.dump(anchors, f, ensure_ascii=False, indent=1)

    if os.path.exists(OUTP):
        try:
            anchors = json.load(open(OUTP, encoding="utf-8"))
            print("  已有锚点 %d 个（续跑）" % len(anchors), flush=True)
            if anchors:
                prev_v = max(v["v"] for v in anchors.values())
        except Exception:
            anchors = {}

    done = 0
    for fi, (f, pidx) in enumerate(byf.items()):
        if a.max_vol and fi >= a.max_vol:
            break
        if "附册" in f:
            continue
        if f in anchors:
            continue
        sp = rowspan.get(f)
        if not sp:
            continue
        g0, g1 = sp
        if g1 - g0 < a.k:
            continue
        best = (-1e9, -1, -1)
        for frac in (0.15, 0.5, 0.85):
            s = g0 + int((g1 - g0 - a.k) * frac)
            e = s + a.k
            for lo in range(0, n_v - a.k, CH):
                hi = min(lo + CH, n_v - a.k)
                if hi <= lo:
                    continue
                S = sim_block(RB[s:e], VB[lo:hi], RL[s:e], VL[lo:hi])
                sc = diag_vote(S)
                o = int(np.argmax(sc))
                if sc[o] > best[0]:
                    best = (float(sc[o]), lo + o, s)
                del S, sc
        sc_v, vpos, rpos = best
        flag = ""
        if vpos <= prev_v:
            flag = "  ⚠ 非单调"
        m = re.match(r"^(\d+)_", f)
        anchors[f] = {"v": int(vpos), "row": int(rpos), "score": round(sc_v, 2),
                      "r0": int(g0), "r1": int(g1),
                      "vol": int(m.group(1)) if m else 0}
        prev_v = vpos
        done += 1
        if done % 5 == 0:
            flush()
        print("  册%3d/%d %-34s 行%-7d -> V%-7d 投票%.2f (均值%.3f)%s"
              % (fi + 1, len(byf), f[:34], rpos, vpos, sc_v, sc_v / a.k, flag), flush=True)

    flush()
    print("册级锚点 %d 个 -> %s（本轮新算 %d，用时 %.0fs）"
          % (len(anchors), a.out, done, time.time() - t0))


if __name__ == "__main__":
    main()
