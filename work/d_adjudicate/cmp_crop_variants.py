# -*- coding: utf-8 -*-
"""D-④ 裁图变体对比：用**模型命中率**客观评判哪种裁法对。

★ 背景
  `_cells` 的格带与真实字形边界错位约半个字 ⇒ 按格带裁出来是**残字**。
  目测不可靠 ⇒ 改用客观判据：把裁图喂给通用 OCR 基线（ft_infer_v4），
  看它读出的字**命中 dc 或 nc** 的比例。
  残字 ⇒ 命中率低；完整字 ⇒ 命中率高。

变体：
  A  band        按格带原样裁（v4 的口径）
  B  band+       格带上下各扩 0.5×格带高
  C  run         取墨迹连续段（含格带中心的那一段）
  D  dp          DP 字符边界切分（yseg.py）

用法：python cmp_crop_variants.py --n 2000
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import Counter

import cv2
import numpy as np
from PIL import Image

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "work", "d_adjudicate"))
import adjudicate_v3 as A  # noqa: E402
import adjudicate_v4 as V4  # noqa: E402
import ocr_tyh_jie_mp as M  # noqa: E402
import yseg  # noqa: E402
from probe_e72_verdict import logsoftmax  # noqa: E402

INK = 150
OCR_DIR = os.path.join(BASE, "books", "yuchuanyuan_ft", "ocr")
IMG_DIR = os.path.join(BASE, "books", "yuchuanyuan_ft", "img", "s100")


def _runs(mask, gap):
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


def trim_x(c):
    m = c < INK
    ys, xs = np.where(m)
    if len(ys) == 0:
        return None
    return c[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def get_strip(src, page, col):
    d = src.doc(page)
    cols = src.cols(page)
    if col >= len(cols):
        return None, None
    it = cols[col]
    g = src.gray(page)
    if g is None:
        return None, None
    x0, x1 = it.get("_x0"), it.get("_x1")
    if x0 is None:
        x0 = int(it["ox"] - it["rx1"] / 2)
        x1 = int(it["ox"] + it["rx1"] / 2)
    top, bottom = d["frame"][0], d["frame"][1]
    strip = g[top:bottom + 1, max(0, x0):x1]
    s = strip[29:-24, :] if strip.shape[0] > 80 else strip
    return s, it


def variants(s, it, cell, seg):
    """返回 {变体名: crop 或 None}"""
    cells = it.get("_cells") or []
    if cell >= len(cells):
        return {}
    aa, bb = cells[cell]
    out = {}
    band = s[aa:bb + 1, :]
    out["A"] = trim_x(band) if band.size else None
    h = bb - aa
    b2 = s[max(0, aa - h // 2):min(s.shape[0], bb + h // 2 + 1), :]
    out["B"] = trim_x(b2) if b2.size else None
    # C：墨迹连续段
    prof = (s < INK).sum(axis=1).astype(float) / max(1, s.shape[1])
    mid = (aa + bb) // 2
    best = None
    for gap in (4, 8, 16, 24):
        rr = _runs(prof > 0.02, gap)
        cand = [r for r in rr if r[1] - r[0] >= 18]
        if not cand:
            continue
        pick = None
        for r in cand:
            if r[0] <= mid <= r[1]:
                pick = r
                break
        if pick is None:
            pick = min(cand, key=lambda r: min(abs(r[0] - mid), abs(r[1] - mid)))
        c = s[pick[0]:pick[1] + 1, :]
        out["C%d" % gap] = trim_x(c) if c.size else None
    # D：DP 切分
    if seg is not None:
        out["D"] = trim_x(s[seg[0]:seg[1] + 1, :])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default=os.path.join(BASE, "work", "d_adjudicate",
                                                  "crop_variant_report.json"))
    a = ap.parse_args()
    t0 = time.time()
    M.INK = INK

    z = np.load(os.path.join(BASE, "work", "ycy_refs_fixed.npz"))
    fpage, fcol, fcell = z["page"], z["col"], z["cell"]

    # 取待人工条目
    rows = []
    with open(os.path.join(BASE, "work", "d_verdict_detail.tsv"), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["conf"] == "待人工":
                rows.append((int(r["rec_pos"]), r["dc"], r["np"]))
    rows = rows[::max(1, len(rows) // a.n)][:a.n]
    print("样本 %d 条" % len(rows), flush=True)

    # 逐栏缓存 DP 切分
    import collections
    mp = collections.defaultdict(dict)
    with open(os.path.join(BASE, "work", "ycy_cell_map.tsv"), encoding="utf-8") as f:
        rd = csv.reader(f, delimiter="\t")
        next(rd)
        for r in rd:
            mp[(int(r[0]), int(r[1]))][int(r[2])] = int(r[3])

    src = Src()
    seg_cache = {}

    def dp_seg(page, col, it, s):
        key = (page, col)
        if key in seg_cache:
            return seg_cache[key]
        txt = it.get("text") or ""
        cells = it.get("_cells") or []
        m = mp.get(key, {})
        priors = []
        for k in range(len(txt)):
            c = m.get(k)
            priors.append((cells[c][0], cells[c][1])
                          if c is not None and c < len(cells) else (0, 0))
        segs = yseg.segment(yseg.ink_profile(s), priors) or []
        seg_cache[key] = segs
        return segs

    crops = collections.defaultdict(list)
    metas = []
    n_dp = 0
    for rp, dc, nc in rows:
        page, col, cell = int(fpage[rp]), int(fcol[rp]), int(fcell[rp])
        s, it = get_strip(src, page, col)
        if s is None or it is None:
            continue
        segs = dp_seg(page, col, it, s)
        txt = it.get("text") or ""
        m = mp.get((page, col), {})
        # 目标字符在栏内文本中的序号
        tp = None
        for k, c in m.items():
            if c == cell:
                tp = k
                break
        seg = None
        if tp is not None and tp < len(segs):
            seg = segs[tp]
        if seg:
            n_dp += 1
        vs = variants(s, it, cell, seg)
        metas.append((rp, dc, nc))
        for k, v in vs.items():
            crops[k].append(v if v is not None else np.zeros((8, 8), np.uint8))
    print("DP 切分可用 %d/%d｜裁图耗时 %.0fs" % (n_dp, len(metas), time.time() - t0),
          flush=True)

    pred, chars = A.make_predictor(os.path.join(BASE, "work", "ft_infer_v4"))
    cls_of = {c: i for i, c in enumerate(chars)}
    report = {}
    for name, arrs in crops.items():
        if not arrs:
            continue
        lgs = V4.rec_logits(pred, chars, [cv2.cvtColor(x, cv2.COLOR_GRAY2BGR)
                                           for x in arrs])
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
                            other=st["other"], empty=st["empty"], fail=st["fail"],
                            hit_rate=round((st["hit_dc"] + st["hit_nc"]) / n, 4))
        print("  变体 %-5s 命中 dc/nc = %d/%d = %.1f%%  (其他 %d 空 %d)"
              % (name, st["hit_dc"] + st["hit_nc"], st["n"],
                 100.0 * (st["hit_dc"] + st["hit_nc"]) / n, st["other"], st["empty"]),
              flush=True)

    json.dump(report, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("-> %s（耗时 %.0fs）" % (a.out, time.time() - t0))


if __name__ == "__main__":
    main()
