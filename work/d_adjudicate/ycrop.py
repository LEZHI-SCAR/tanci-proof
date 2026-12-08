# -*- coding: utf-8 -*-
"""《玉釧緣》刻本单字裁图（按**墨迹连续段**，而非格带）。

★ 为什么不能用 `_cells` 的格带
  `_cells` 来自 `jie_grid.split_cells()` = **FFT 等距网格 + 局部微调**，
  格界与实际字形**不对齐**（实测 p75/c3：站 字高约 100 px，
  格带只有 76 px 且相位偏半格 ⇒ 裁出来是**残字**）。
  目视：dc=站 的图只剩上半截。

★ 本模块的做法
  1) 取该栏去框线后的条带（与 OCR 管线同口径：g[top+29 : bottom+1-24]）
  2) 去掉**界栏竖线**（近乎整列有墨的列）
  3) 按行墨投影切出**墨迹连续段**（间隙 ≤ merge_gap 视为同一字）
  4) 取与目标格带重叠最多的那一段 → **完整字**
  5) 再按 x 方向墨迹收紧白边

返回 numpy uint8 灰度图（失败返回 None）。
"""
import json
import os
import sys

import numpy as np
from PIL import Image

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

INK = 150
OCR_DIR = os.path.join(BASE, "books", "yuchuanyuan_ft", "ocr")
IMG_DIR = os.path.join(BASE, "books", "yuchuanyuan_ft", "img", "s100")
MERGE_GAP = 12          # 间隙 ≤12px 视为同一字内部
MIN_H = 20
MIN_W = 8


class Source:
    """页图 / 页 json 的 LRU 缓存。"""

    def __init__(self, maxsize=6):
        self.max = maxsize
        self.g = {}
        self.j = {}
        self._order_g = []
        self._order_j = []

    def gray(self, page):
        if page in self.g:
            self._order_g.remove(page)
            self._order_g.append(page)
            return self.g[page]
        p = os.path.join(IMG_DIR, "p%05d.png" % page)
        a = np.array(Image.open(p).convert("L")) if os.path.exists(p) else None
        self.g[page] = a
        self._order_g.append(page)
        while len(self._order_g) > self.max:
            self.g.pop(self._order_g.pop(0), None)
        return a

    def doc(self, page):
        if page in self.j:
            self._order_j.remove(page)
            self._order_j.append(page)
            return self.j[page]
        p = os.path.join(OCR_DIR, "p%04d.json" % page)
        d = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
        self.j[page] = d
        self._order_j.append(page)
        while len(self._order_j) > self.max:
            self.j.pop(self._order_j.pop(0), None)
        return d

    def cols(self, page):
        return sorted(self.doc(page).get("items", []), key=lambda x: -x["ox"])


def _runs(mask, gap):
    """bool 数组 → [(start, end)] 连续段。

    ★ gap = 两段之间允许的**空白行数**（不是索引差）。
      索引差 = 空白行数 + 1 ⇒ 判定须用 `i - p - 1 > gap`，
      否则相邻墨行会被判成"有间隙"而逐行拆开。
    """
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return []
    out = []
    s = idx[0]
    p = idx[0]
    for i in idx[1:]:
        if i - p - 1 > gap:
            out.append((int(s), int(p)))
            s = i
        p = i
    out.append((int(s), int(p)))
    return out


def char_crop(src, page, col, cell, want_run=True):
    """裁目标格的完整字形（numpy uint8 灰度）。失败返回 None。"""
    g = src.gray(page)
    d = src.doc(page)
    if g is None:
        return None
    cols = src.cols(page)
    if col >= len(cols):
        return None
    it = cols[col]
    cells = it.get("_cells") or []
    if cell >= len(cells):
        return None
    aa, bb = cells[cell]
    if bb - aa < 12:
        return None
    x0, x1 = it.get("_x0"), it.get("_x1")
    if x0 is None:
        x0 = int(it["ox"] - it["rx1"] / 2)
        x1 = int(it["ox"] + it["rx1"] / 2)
    top = d["frame"][0]
    bottom = d["frame"][1]
    strip = g[top:bottom + 1, max(0, x0):x1]
    if strip.shape[0] <= 80:
        s = strip
    else:
        s = strip[29:-24, :]
    if s.size == 0:
        return None
    # ---- 行墨投影（排除界栏竖线）----
    colprof = (s < INK).sum(axis=0)
    keep = colprof < 0.90 * s.shape[0]
    if keep.sum() < MIN_W:
        keep = np.ones(s.shape[1], dtype=bool)
    rowink = (s[:, keep] < INK).sum(axis=1)
    band = np.zeros(s.shape[0], dtype=bool)
    if want_run:
        for (r0, r1) in _runs(rowink > 0, MERGE_GAP):
            if r1 - r0 >= MIN_H:
                band[r0:r1 + 1] = True
        if not band.any():
            return None
    # ---- 目标格带 → 所属墨迹段 ----
    y0, y1 = aa, bb
    if want_run:
        mid = (aa + bb) // 2
        best = None
        for (r0, r1) in _runs(band, 0):
            if r0 <= mid <= r1:
                best = (r0, r1)
                break
        if best is None:                       # 落在白缝里 → 取重叠最多的一段
            ov = [(max(0, min(r1, bb) - max(r0, aa)), r0, r1)
                  for (r0, r1) in _runs(band, 0)]
            ov = [o for o in ov if o[0] > 0]
            if not ov:
                return None
            ov.sort(reverse=True)
            best = (ov[0][1], ov[0][2])
        y0, y1 = best
    else:
        y0, y1 = aa, bb
    crop = s[y0:y1 + 1, :]
    if crop.size == 0:
        return None
    m = crop < INK
    if m.mean() < 0.02:
        return None
    ys, xs = np.where(m)
    return crop[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def column_strip(src, page, col, cell, span=5.5):
    """**连续**栏图像（目标上下各 span 个格高），并把目标格带画红框。

    ★ 为什么用连续图而不是逐格裁：
      `_cells` 的格带与真实字形错位约半格 ⇒ 逐格裁是残字；
      连续图里每个字都是**完整**的，人可读；
      红框标出目标格的近似位置，配合文字上下文定位。

    返回 (PIL.Image, 目标格在图内的 y 区间) 或 (None, None)。
    """
    from PIL import ImageDraw
    g = src.gray(page)
    d = src.doc(page)
    if g is None:
        return None, None
    cols = src.cols(page)
    if col >= len(cols):
        return None, None
    it = cols[col]
    cells = it.get("_cells") or []
    if cell >= len(cells):
        return None, None
    aa, bb = cells[cell]
    x0, x1 = it.get("_x0"), it.get("_x1")
    if x0 is None:
        x0 = int(it["ox"] - it["rx1"] / 2)
        x1 = int(it["ox"] + it["rx1"] / 2)
    top, bottom = d["frame"][0], d["frame"][1]
    strip = g[top:bottom + 1, max(0, x0):x1]
    if strip.shape[0] <= 80:
        s = strip
    else:
        s = strip[29:-24, :]
    if s.size == 0:
        return None, None
    h = bb - aa
    y0 = max(0, aa - int(span * h))
    y1 = min(s.shape[0] - 1, bb + int(span * h))
    if y1 <= y0:
        return None, None
    seg = s[y0:y1 + 1, :]
    # 横向收紧到墨迹范围（省体积，字形不受影响）
    m = seg < INK
    if m.any():
        xs = np.where(m.any(axis=0))[0]
        xa = max(0, int(xs.min()) - 8)
        xb = min(seg.shape[1] - 1, int(xs.max()) + 8)
        seg = seg[:, xa:xb + 1]
    img = Image.fromarray(seg).convert("RGB")
    dr = ImageDraw.Draw(img)
    dr.rectangle([0, aa - y0, img.width - 1, bb - y0], outline=(200, 0, 0), width=3)
    return img, (aa - y0, bb - y0)


def column_full(src, page, col, cell):
    """整栏图（目标格红框）。用于疑难件回看。"""
    from PIL import ImageDraw
    g = src.gray(page)
    d = src.doc(page)
    if g is None:
        return None
    cols = src.cols(page)
    if col >= len(cols):
        return None
    it = cols[col]
    cells = it.get("_cells") or []
    if cell >= len(cells):
        return None
    aa, bb = cells[cell]
    x0, x1 = it.get("_x0"), it.get("_x1")
    if x0 is None:
        x0 = int(it["ox"] - it["rx1"] / 2)
        x1 = int(it["ox"] + it["rx1"] / 2)
    top, bottom = d["frame"][0], d["frame"][1]
    strip = g[top:bottom + 1, max(0, x0):x1]
    if strip.shape[0] <= 80:
        s = strip
    else:
        s = strip[29:-24, :]
    if s.size == 0:
        return None
    img = Image.fromarray(s).convert("RGB")
    ImageDraw.Draw(img).rectangle([0, aa, img.width - 1, bb], outline=(200, 0, 0),
                                  width=3)
    return img
