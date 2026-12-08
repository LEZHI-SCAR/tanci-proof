# -*- coding: utf-8 -*-
"""诊断：几何断句在真实页上的表现（干净实现，避免变量遮蔽）。"""
import sys, json, os
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import numpy as np
import make_final as M

PAGE = int(sys.argv[1]) if len(sys.argv) > 1 else 300
THR = int(sys.argv[2]) if len(sys.argv) > 2 else 20


def dp_split(runs, text, thr):
    chars = [c for c in text if not c.isspace()]
    n = len(chars)
    if n == 0:
        return []
    gaps = [runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)]
    bounds = []
    st = 0
    for i, g in enumerate(gaps):
        if g >= thr:
            bounds.append((st, i + 1))
            st = i + 1
    bounds.append((st, len(runs)))
    total_w = runs[-1][1] - runs[0][0]
    pitch = total_w / n
    n_run = len(runs)
    INF = float("inf")
    f = np.full((n + 1, n_run + 1), INF)
    bk = np.zeros((n + 1, n_run + 1), dtype=np.int32)
    f[0, 0] = 0.0
    for i in range(n):
        for j in range(n_run):
            if f[i, j] == INF:
                continue
            for kk in range(1, 4):
                jj = j + kk
                if jj > n_run:
                    break
                w = runs[jj - 1][1] - runs[j][0]
                c = f[i, j] + (w / pitch - 1.0) ** 2
                if c < f[i + 1, jj]:
                    f[i + 1, jj] = c
                    bk[i + 1, jj] = j
    bj, bv = n_run, INF
    for j in range(n_run + 1):
        if f[n, j] < bv:
            bv, bj = f[n, j], j
    if bv == INF:
        return [text]
    seg = [None] * n
    j = bj
    for i in range(n, 0, -1):
        pj = int(bk[i, j])
        seg[i - 1] = (pj, j)
        j = pj
    out = []
    for (a, b) in bounds:
        buf = [chars[i] for i in range(n) if seg[i][0] < b and seg[i][1] > a]
        t = "".join(buf)
        if t:
            out.append(t)
    return out


def main():
    d = json.load(open(os.path.join("ocr_cht", "p%04d.json" % PAGE), encoding="utf-8"))
    items = d["items"]
    ordered = M.order_columns(items, d.get("W", 0), d.get("H", 0))
    rot = M.PageRenderer.get(PAGE)
    H, W = rot.shape
    scale = M.WORK_SCALE / M.CONF_SCALE
    print("page %d  thr=%d" % (PAGE, THR))
    for idx, it in enumerate(ordered):
        text = M.clean_text(it.get("text", ""))
        if not text:
            continue
        x0 = max(0, int(it["rx0"] * scale)); x1 = min(W, int(it["rx1"] * scale))
        y0 = max(0, int(it["ry0"] * scale)); y1 = min(H, int(it["ry1"] * scale))
        if x1 - x0 < 20 or y1 - y0 < 5:
            print("#%-2d [无几何] %s" % (idx, text[:50]))
            continue
        strip = rot[y0:y1, x0:x1]
        prof = (strip < 150).sum(axis=0)
        runs = M.ink_runs(prof)
        if len(runs) < 2:
            print("#%-2d [单段] %s" % (idx, text[:50]))
            continue
        us = dp_split(runs, text, THR)
        print("#%-2d 单元%2d  %s" % (idx, len(us), " | ".join(us[:14])))


if __name__ == "__main__":
    main()
