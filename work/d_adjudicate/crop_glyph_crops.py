"""
D-⑮：从 refs 直接裁「歧义字」位置的红框图（不依赖裁决包）

原因：zoom_all 是按**裁决包 id** 建的，而歧义字位置只有 4% 在裁决包里 ⇒ 绝大多数没有现成图。

流程：
  rec_pos → ycy_refs_fixed.npz → (page, col, cell)
           → OCR 页 json 的 _cells → 该格在栏内的上下边界
           → 切出该格（去掉白边）→ 放大到目标宽
"""
import os, sys, json, collections
import numpy as np
from PIL import Image

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PACK = os.path.join(BASE, "work", "d_adjudicate")
OCR_DIR = os.path.join(BASE, "books", "yuchuanyuan_ft", "ocr")
IMG_DIR = os.path.join(BASE, "books", "yuchuanyuan_ft", "img", "s100")
OUT = os.path.join(PACK, "glyph_crops")
INK = 150
TARGET_W = 200          # 目标宽（与裁决包 zoom 同量级，便于对照）


_PAGE_CACHE = {}
_JSON_CACHE = {}


def _get_page_img(page):
    """页图缓存（同一页多次裁图时只读一次盘）"""
    if page not in _PAGE_CACHE:
        ip = os.path.join(IMG_DIR, "p%05d.png" % page)
        if not os.path.exists(ip):
            _PAGE_CACHE[page] = None
        else:
            _PAGE_CACHE[page] = np.array(Image.open(ip).convert("L"))
    return _PAGE_CACHE[page]


def crop_one(page, col, cell, zoom_h=None, out_path=None):
    jp = os.path.join(OCR_DIR, "p%04d.json" % page)
    ip = os.path.join(IMG_DIR, "p%05d.png" % page)
    if not (os.path.exists(jp) and os.path.exists(ip)):
        return None
    if page not in _JSON_CACHE:
        _JSON_CACHE[page] = json.load(open(jp, encoding="utf-8"))
    d = _JSON_CACHE[page]
    cols = sorted(d.get("items", []), key=lambda x: -x["ox"])
    if col >= len(cols):
        return None
    it = cols[col]
    cells = it.get("_cells") or []
    if cell >= len(cells):
        return None
    x0, x1 = it["_x0"], it["_x1"]
    top = d["frame"][0]
    g = _get_page_img(page)
    if g is None:
        return None
    H, W = g.shape
    x0 = max(0, x0); x1 = min(W, x1)
    if x1 <= x0:
        return None

    # 该栏的可读区（与 OCR 管线一致：上 29、下 24）
    strip = g[top: d["frame"][1] + 1, x0:x1]
    if strip.shape[0] <= 80:
        s = strip
    else:
        s = strip[29:-24, :]
    if s.size == 0:
        return None

    # 该格在 s 中的上下边界
    aa, bb = cells[cell]
    aa = max(0, min(aa, s.shape[0] - 1))
    bb = max(aa + 1, min(bb, s.shape[0]))
    band = s[aa:bb, :]
    if band.size == 0:
        return None

    # 墨迹投影：取该格内实际有墨的上下边界（格带与字形有相位偏移 ⇒ 用墨修正）
    m = band < INK
    if m.sum() < 20:
        return None
    rows = np.where(m.sum(axis=1) > 0)[0]
    r0, r1 = rows.min(), rows.max()
    if r1 - r0 < 6:
        return None
    crop = band[r0:r1 + 1, :]
    mm = crop < INK
    ys, xs = np.where(mm)
    crop = crop[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    im = Image.fromarray(crop).convert("RGB")
    w = TARGET_W
    h = max(1, int(im.height * w / im.width))
    im = im.resize((w, h), Image.LANCZOS)
    canvas = Image.new("RGB", (w + 24, h + 24), 255)
    canvas.paste(im, (12, 12))
    if out_path:
        canvas.save(out_path)
    return canvas


def main():
    import csv
    os.makedirs(OUT, exist_ok=True)
    todo = list(csv.DictReader(
        open(os.path.join(BASE, "work", "ycy_glyph_todo.tsv"), encoding="utf-8"), delimiter="\t"))
    z = np.load(os.path.join(BASE, "work", "ycy_refs_fixed.npz"))
    fp, fc, fce = z["page"], z["col"], z["cell"]
    ok = fail = 0
    for r in todo:
        N = int(r["刻第N字"])
        if N >= len(fp):
            fail += 1
            continue
        p = os.path.join(OUT, "z_%05d.png" % N)
        res = crop_one(int(fp[N]), int(fc[N]), int(fce[N]), out_path=p)
        if res is None:
            fail += 1
        else:
            ok += 1
    print("裁图：成功 %d，失败 %d（待核表 %d 条）" % (ok, fail, len(todo)))
    print("输出：%s" % OUT)


if __name__ == "__main__":
    main()
