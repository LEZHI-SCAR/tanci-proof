# -*- coding: utf-8 -*-
"""D-④ 裁图变体 v2：加入**栏内相位偏移 δ** 估计。

★ 动机
  `_cells` 的格带与真实字形边界**系统性错位约半格**（实测站 字偏 −46px）。
  但格带是**均匀网格**（pitch ≈ 真实字距），错的是**相位**。
  ⇒ 只需给每栏估一个 δ，把格带整体平移 δ，边界就落到字缝上。

★ δ 的估法
  Score(δ) = Σ_{k∈有字的格} [ profile[aa_k+δ] + profile[bb_k+δ] ]
  边界落在字缝（墨量最低）⇒ 取 argmin。δ 范围 ±0.5×格带中位高。

用法：python cmp_crop_variants2.py --n 600
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import Counter, defaultdict

import cv2
import numpy as np
from PIL import Image

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "work", "d_adjudicate"))
import adjudicate_v3 as A  # noqa: E402
import adjudicate_v4 as V4  # noqa: E402
import ocr_tyh_jie_mp as M  # noqa: E402
from probe_e72_verdict import logsoftmax  # noqa: E402

INK = 150
OCR_DIR = os.path.join(BASE, "books", "yuchuanyuan_ft", "ocr")
IMG_DIR = os.path.join(BASE, "books", "yuchuanyuan_ft", "img", "s100")


def runs_of(mask, gap):
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return []
    out = []
    s = p = idx[0]
    for i in idx[1:]:
        if i - p - 1 > gap:
            out.append((int(s), int(p)))
            s = i
        p = i
    out.append((int(s), int(p)))
    return out


def trim_x(c):
    m = c < INK
    ys, xs = np.where(m)
    if len(ys) == 0:
        return None
    return c[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


class Src:
    def __init__(self):
        self.g = {}
        self.j = {}

    def gray(self, p):
        if p not in self.g:
            f = os.path.join(IMG_DIR, "p%05d.png" % p)
            self.g[p] = np.array(Image.open(f).convert("L")) if os.path.exists(f) else None
        return self.g[p]

    def doc(self, p):
        if p not in self.j:
            f = os.path.join(OCR_DIR, "p%04d.json" % p)
            self.j[p] = json.load(open(f, encoding="utf-8")) if os.path.exists(f) else {}
        return self.j[p]

    def cols(self, p):
        return sorted(self.doc(p).get("items", []), key=lambda x: -x["ox"])


def estimate_delta(prof, cells, used_cells, pitch):
    """最小化 Σ profile[边界+δ]。"""
    lo = max(1, int(-0.55 * pitch))
    hi = min(len(prof) - 2, int(0.55 * pitch))
    if hi < lo:
        return 0
    best, bd = None, 0
    for d in range(lo, hi + 1):
        s = 0.0
        ok = True
        for c in used_cells:
            aa, bb = cells[c]
            if aa + d < 0 or bb + d >= len(prof):
                ok = False
                break
            s += prof[aa + d] + prof[bb + d]
        if not ok:
            continue
        if best is None or s < best:
            best, bd = s, d
    return bd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    a = ap.parse_args()
    t0 = time.time()
    M.INK = INK

    # 全局流索引：rec_pos -> (page, col, txt_pos)
    import glob
    import build_ft_dataset as BFD
    sidx = []
    for f in sorted(glob.glob(os.path.join(OCR_DIR, "p*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        page = int(d["page"])
        for ci, it in enumerate(sorted(d.get("items", []), key=lambda x: -x["ox"])):
            txt = it.get("text", "") or ""
            cells = it.get("_cells", []) or []
            if not cells or not txt or len(txt) > len(cells):
                continue
            for mm in BFD.HAN.finditer(txt):
                gi = mm.start()
                if gi >= len(cells):
                    break
                sidx.append((page, ci, gi))
    print("流 %d 字" % len(sidx), flush=True)

    # 栏内 txt_pos -> cell
    map_by_col = defaultdict(dict)
    with open(os.path.join(BASE, "work", "ycy_cell_map.tsv"), encoding="utf-8") as f:
        rd = csv.reader(f, delimiter="\t")
        next(rd)
        for r in rd:
            map_by_col[(int(r[0]), int(r[1]))][int(r[2])] = int(r[3])

    rows = []
    with open(os.path.join(BASE, "work", "d_verdict_detail.tsv"), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["conf"] == "待人工":
                rows.append((int(r["rec_pos"]), r["dc"], r["np"]))
    rows = rows[::max(1, len(rows) // a.n)][:a.n]
    print("样本 %d" % len(rows), flush=True)

    src = Src()
    col_cache = {}
    crops = defaultdict(list)
    metas = []
    dstat = []

    def col_info(page, ci):
        key = (page, ci)
        if key in col_cache:
            return col_cache[key]
        d = src.doc(page)
        cols = src.cols(page)
        if ci >= len(cols):
            col_cache[key] = None
            return None
        it = cols[ci]
        cells = it.get("_cells") or []
        g = src.gray(page)
        if g is None or not cells:
            col_cache[key] = None
            return None
        x0, x1 = it.get("_x0"), it.get("_x1")
        if x0 is None:
            x0 = int(it["ox"] - it["rx1"] / 2)
            x1 = int(it["ox"] + it["rx1"] / 2)
        top, bottom = d["frame"][0], d["frame"][1]
        strip = g[top:bottom + 1, max(0, x0):x1]
        s = strip[29:-24, :] if strip.shape[0] > 80 else strip
        prof = (s < INK).sum(axis=1).astype(float) / max(1, s.shape[1])
        m = map_by_col.get(key, {})
        used = sorted(set(m.values()))
        hs = [cells[c][1] - cells[c][0] for c in used if c < len(cells)]
        pitch = float(np.median(hs)) if hs else 80.0
        delta = estimate_delta(prof, cells, used, pitch)
        col_cache[key] = (s, cells, prof, delta, pitch, m)
        return col_cache[key]

    for rp, dc, nc in rows:
        if rp >= len(sidx):
            continue
        page, ci, tp = sidx[rp]
        info = col_info(page, ci)
        if info is None:
            continue
        s, cells, prof, delta, pitch, m = info
        # 目标字符的格号
        cell = m.get(tp)
        if cell is None or cell >= len(cells):
            continue
        aa, bb = cells[cell]
        y0, y1 = aa + delta, bb + delta
        if y0 < 0 or y1 >= s.shape[0] or y1 <= y0:
            continue
        band = s[y0:y1 + 1, :]
        vA = trim_x(s[aa:bb + 1, :]) if bb < s.shape[0] else None
        vS = trim_x(band)
        # S+run：平移后取含中心的墨迹段（gap=2）
        vR = None
        rr = [x for x in runs_of(prof > 0.02, 2) if x[1] - x[0] >= 18]
        if rr:
            mid = (y0 + y1) // 2
            pick = None
            for x in rr:
                if x[0] <= mid <= x[1]:
                    pick = x
                    break
            if pick is None:
                pick = min(rr, key=lambda x: min(abs(x[0] - mid), abs(x[1] - mid)))
            vR = trim_x(s[pick[0]:pick[1] + 1, :])
        # S+run0：gap=0
        vR0 = None
        rr0 = [x for x in runs_of(prof > 0.02, 0) if x[1] - x[0] >= 18]
        if rr0:
            mid = (y0 + y1) // 2
            pick = None
            for x in rr0:
                if x[0] <= mid <= x[1]:
                    pick = x
                    break
            if pick is None:
                pick = min(rr0, key=lambda x: min(abs(x[0] - mid), abs(x[1] - mid)))
            vR0 = trim_x(s[pick[0]:pick[1] + 1, :])
        metas.append((rp, dc, nc))
        for nm, v in (("A", vA), ("S", vS), ("SR2", vR), ("SR0", vR0)):
            crops[nm].append(v if v is not None else np.zeros((8, 8), np.uint8))
        dstat.append(delta)

    print("δ 统计：均值 %.1f 中位 %.0f 绝对值中位 %.0f" % (
        np.mean(dstat), np.median(dstat), np.median(np.abs(dstat))))
    print("裁图耗时 %.0fs" % (time.time() - t0), flush=True)

    pred, chars = A.make_predictor(os.path.join(BASE, "work", "ft_infer_v4"))
    report = {}
    for name, arrs in crops.items():
        lgs = V4.rec_logits(pred, chars, [cv2.cvtColor(x, cv2.COLOR_GRAY2BGR) for x in arrs])
        st = Counter()
        for (rp, dc, nc), lg in zip(metas, lgs):
            if lg is None:
                st["fail"] += 1
                continue
            lp = logsoftmax(lg)
            txt = A.ctc_decode(lp.argmax(axis=1), chars)
            st["n"] += 1
            if txt == dc:
                st["hit_dc"] += 1
            elif txt == nc:
                st["hit_nc"] += 1
            elif txt:
                st["other"] += 1
            else:
                st["empty"] += 1
        n = max(1, st["n"])
        report[name] = dict(n=st["n"], hit_dc=st["hit_dc"], hit_nc=st["hit_nc"],
                            other=st["other"], empty=st["empty"],
                            hit_rate=round((st["hit_dc"] + st["hit_nc"]) / n, 4))
        print("  变体 %-5s 命中 dc/nc = %d/%d = %.1f%%  (其他 %d 空 %d)"
              % (name, st["hit_dc"] + st["hit_nc"], st["n"],
                 100.0 * (st["hit_dc"] + st["hit_nc"]) / n, st["other"], st["empty"]),
              flush=True)
    json.dump(report, open(os.path.join(BASE, "work", "d_adjudicate",
                                        "crop_variant_report2.json"), "w",
                           encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
