# -*- coding: utf-8 -*-
"""D-④ 判读图版生成：把裁决包的条目拼成「可批量目视」的图版。

用途：给（人或会话内的多模态模型）逐条判读
      「刻本此处刻的是 A（刻本 OCR 字）还是 B（整理本正字）」。
每格 = 目标字 ± 上下各约一个字 + 顶栏标注（序号 / A / B）。

用法：
  python make_sheets.py --n 200 --per 16 --out work/d_adjudicate/_sheets
  python make_sheets.py --ids 0,1,2 --per 6
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PACK = os.path.join(BASE, "work", "d_adjudicate")
OUT = os.path.join(PACK, "_sheets")
RED = (200, 0, 0)


def find_box(img):
    """在栏图里定位红框（返回 top, bottom 行号）。"""
    a = np.array(img.convert("RGB"))
    m = (a[:, :, 0] > 150) & (a[:, :, 1] < 90) & (a[:, :, 2] < 90)
    rows = np.where(m.any(axis=1))[0]
    if len(rows) == 0:
        return None
    return int(rows.min()), int(rows.max())


FONT_CACHE = {}


def get_font(size=17):
    key = size
    if key in FONT_CACHE:
        return FONT_CACHE[key]
    f = None
    for cand in (r"C://Windows//Fonts//msyh.ttc", r"C://Windows//Fonts//simsun.ttc",
                 r"C://Windows//Fonts//simhei.ttf"):
        if os.path.exists(cand):
            try:
                f = ImageFont.truetype(cand, size)
                break
            except Exception:
                pass
    if f is None:
        f = ImageFont.load_default()
    FONT_CACHE[key] = f
    return f


def tile(item, TW=400, ctx=1.35, blind=False):
    sp = item["strip"]
    if not sp:
        return None, None
    p = os.path.join(PACK, sp)
    if not os.path.exists(p):
        return None, None
    img = Image.open(p).convert("RGB")
    box = find_box(img)
    if box is None:
        return None, None
    y0, y1 = box
    h = max(8, y1 - y0)
    a = max(0, y0 - int(h * ctx))
    b = min(img.height, y1 + int(h * ctx))
    crop = img.crop((0, a, img.width, b))
    sc = TW / float(crop.width)
    crop = crop.resize((TW, max(1, int(crop.height * sc))), Image.LANCZOS)
    label = ("#%s" % item["id"]) if blind else ("#%s   A=%s   B=%s" % (item["id"], item["dc"], item["nc"]))
    LH = 30
    out = Image.new("RGB", (TW, crop.height + LH), 255)
    out.paste(crop, (0, LH))
    d = ImageDraw.Draw(out)
    d.rectangle([0, 0, TW - 1, LH - 1], fill=(255, 238, 210))
    d.text((5, 5), label, fill=(150, 20, 20), font=get_font(18))
    d.rectangle([0, LH - 1, TW - 1, out.height - 1], outline=(200, 195, 180))
    return out, (a, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--per", type=int, default=16)
    ap.add_argument("--ids", default="")
    ap.add_argument("--tier", default="C")
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--blind", action="store_true")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()

    items = []
    with open(os.path.join(PACK, "items.tsv"), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            items.append(r)
    if a.ids:
        want = set(int(x) for x in a.ids.split(","))
        items = [it for it in items if int(it["id"]) in want]
    else:
        if a.tier:
            items = [it for it in items if it["tier"] == a.tier]
        items = items[:a.n]

    os.makedirs(a.out, exist_ok=True)
    tiles = []
    for it in items:
        t, _ = tile(it, blind=a.blind)
        if t is None:
            continue
        tiles.append((t, it))
    print("可用条目 %d（请求 %d）" % (len(tiles), len(items)))

    cols = a.cols
    per = max(cols, (a.per // cols) * cols)
    rows = per // cols
    nsheet = 0
    for si in range(0, len(tiles), per):
        chunk = tiles[si:si + per]
        tw = chunk[0][0].width
        th = chunk[0][0].height
        sheet = Image.new("RGB", (tw * cols + 6 * (cols + 1),
                                  th * rows + 6 * (rows + 1)), (250, 248, 242))
        for k, (t, it) in enumerate(chunk):
            r, c = divmod(k, cols)
            sheet.paste(t, (6 + c * (tw + 6), 6 + r * (th + 6)))
        p = os.path.join(a.out, "sheet_%02d.png" % nsheet)
        sheet.save(p)
        ids = ",".join(str(it["id"]) for _, it in chunk)
        with open(os.path.join(a.out, "sheet_%02d.ids" % nsheet), "w",
                  encoding="utf-8") as f:
            f.write(ids)
        print("  %s  %d 条  ids=%s" % (os.path.basename(p), len(chunk), ids))
        nsheet += 1
    print("-> %s" % a.out)


if __name__ == "__main__":
    main()
