# -*- coding: utf-8 -*-
"""D-④ 验收：新旧两套格位裁图并排对照（目视判读）。

输出：work/d_adjudicate/_verify_old_new.png
      上排 = 旧口径（cells[字符下标]）　下排 = 新口径（修正映射）
      每格上标注 dc（该位置刻本应有的字）

用法：python verify_crops.py --n 12
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
import build_ft_dataset as BFD  # noqa: E402

INK = 150
OCR_DIR = os.path.join(BASE, "books", "yuchuanyuan_ft", "ocr")
IMG_DIR = os.path.join(BASE, "books", "yuchuanyuan_ft", "img", "s100")
OUT_PNG = os.path.join(BASE, "work", "d_adjudicate", "_verify_old_new.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--start", type=int, default=0)
    a = ap.parse_args()

    rec, refs_old, _, _ = BFD.rebuild_stream_ft()
    z = np.load(os.path.join(BASE, "work", "ycy_refs_fixed.npz"))
    fpage, fcol, fcell = z["page"], z["col"], z["cell"]

    rows = []
    with open(os.path.join(BASE, "work", "d_verdict_detail.tsv"), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["conf"] == "待人工":
                rows.append(r)
    rows = rows[a.start:a.start + a.n]

    pg, pj = {}, {}

    def gray(p):
        if p not in pg:
            pg[p] = np.array(Image.open(os.path.join(IMG_DIR, "p%05d.png" % p)).convert("L"))
        return pg[p]

    def jdoc(p):
        if p not in pj:
            pj[p] = json.load(open(os.path.join(OCR_DIR, "p%04d.json" % p), encoding="utf-8"))
        return pj[p]

    def crop(page, col, cell):
        g = gray(page)
        d = jdoc(page)
        cols = sorted(d.get("items", []), key=lambda x: -x["ox"])
        if col >= len(cols):
            return None
        cells = cols[col].get("_cells") or []
        if cell >= len(cells):
            return None
        aa, bb = cells[cell]
        if bb - aa < 12:
            return None
        it = cols[col]
        x0 = int(it["ox"] - it["rx1"] / 2)
        x1 = int(it["ox"] + it["rx1"] / 2)
        top = d["frame"][0]
        c = g[top + 29 + aa:top + 29 + bb, max(0, x0):x1]
        if c.size == 0 or (c < INK).mean() < 0.03:
            return None
        m = c < INK
        ys, xs = np.where(m)
        if len(ys) == 0:
            return None
        return c[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    top_row, bot_row = [], []
    for r in rows:
        rp = int(r["rec_pos"])
        dc = r["dc"]
        po, co, go = [int(x) for x in refs_old[rp]]
        pn, cn_, gn = int(fpage[rp]), int(fcol[rp]), int(fcell[rp])
        top_row.append((crop(po, co, go), dc, "旧格%d" % go))
        bot_row.append((crop(pn, cn_, gn), dc, "新格%d" % gn))

    CW = 190
    def sheet(rowdata, title):
        tiles = []
        for arr, dc, tag in rowdata:
            if arr is None:
                t = Image.new("L", (CW, 120), 240)
            else:
                t = Image.fromarray(arr).convert("RGB")
                t = t.resize((CW, max(1, int(t.height * CW / t.width))))
            d = ImageDraw.Draw(t)
            d.text((3, 3), "dc=%s %s" % (dc, tag), fill=(0, 0, 255))
            tiles.append(t)
        H = max(t.height for t in tiles) + 16
        s = Image.new("RGB", (CW * len(tiles), H), 255)
        for i, t in enumerate(tiles):
            s.paste(t, (i * CW, 16))
        d = ImageDraw.Draw(s)
        d.text((4, 3), title, fill=(200, 0, 0))
        return s
    s1 = sheet(top_row, "OLD  refs = cells[char_index]")
    s2 = sheet(bot_row, "NEW  refs = fixed cell map")
    out = Image.new("RGB", (max(s1.width, s2.width), s1.height + s2.height), 255)
    out.paste(s1, (0, 0))
    out.paste(s2, (0, s1.height))
    out.save(OUT_PNG)
    print("-> %s  (%dx%d)" % (OUT_PNG, out.width, out.height))
    print("上排=旧 下排=新；dc 标注即该位置刻本应有的字")


if __name__ == "__main__":
    main()
