# -*- coding: utf-8 -*-
"""
D-⑮：歧义字证据图 v2 —— 用「栏 + 栏内位 → 格位边界」精确定位

**坐标链**（本轮突破，已验证）：
  待核表「刻第N字」= **正文序**（含卷题等非刻本内容）
  refs_fixed 下标 = **刻本流序**（不含卷题）⇒ 两者不可直接互用
  ⇒ 但 **refs[rec_pos] 对裁决包条目完全正确**（id0「鉄」栏内位4、id1「聪」位12、id2「进」位6）
  ⇒ 改走「栏 + 栏内位」：用 4-gram 倒排把上下文定位到栏（66.9% 命中），
     再用 **cell_map 正向查**（page,col,txt_pos）→ cell_idx → 取该格真实边界 → 裁字。

**证据图形式**：单字横排拼接（to_line_image），目标字加红框；顶部标该栏文字序列（目标字【】高亮）。
"""
import csv, json, os, re, collections
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PACK = os.path.join(BASE, "work", "d_adjudicate")
OCR = os.path.join(BASE, "books", "yuchuanyuan_ft", "ocr")
IMG = os.path.join(BASE, "books", "yuchuanyuan_ft", "img", "s100")
LOC = os.path.join(PACK, "glyph_locate.tsv")
CELLMAP = os.path.join(BASE, "work", "ycy_cell_map.tsv")
OUT = os.path.join(PACK, "glyph_crops")
INK = 150
_f = None


def font(sz=18):
    global _f
    if _f is None:
        for c in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simsun.ttc"):
            if os.path.exists(c):
                try:
                    _f = ImageFont.truetype(c, sz); break
                except Exception:
                    pass
        if _f is None:
            _f = ImageFont.load_default()
    return _f


def load_cellmap():
    """(page,col) → {txt_pos: cell_idx}"""
    cm = collections.defaultdict(dict)
    with open(CELLMAP, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["page"] == "page":
                continue
            cm[(int(r["page"]), int(r["col"]))][int(r["txt_pos"])] = int(r["cell_idx"])
    return cm


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = list(csv.DictReader(open(LOC, encoding="utf-8"), delimiter="\t"))
    cm = load_cellmap()
    print("定位 %d 条，cell_map %d 栏" % (len(rows), len(cm)))
    jc, ic = {}, {}
    ok = fail = 0
    for r in rows:
        N = int(r["N"]); page = int(r["page"]); col = int(r["col"]); off = int(r["off"])
        try:
            if page not in jc:
                jc[page] = json.load(open(os.path.join(OCR, "p%04d.json" % page), encoding="utf-8"))
                ic[page] = np.array(Image.open(os.path.join(IMG, "p%05d.png" % page)).convert("L"))
            d = jc[page]; g = ic[page]
            cols = sorted(d.get("items", []), key=lambda x: -x["ox"])
            if col >= len(cols):
                fail += 1; continue
            it = cols[col]
            cells = it.get("_cells") or []
            m = cm.get((page, col), {})
            cell = m.get(off)
            if cell is None or cell >= len(cells):
                fail += 1; continue
            x0, x1 = it.get("_x0"), it.get("_x1")
            if x0 is None:
                x0 = int(it["ox"] - it["rx1"] / 2); x1 = int(it["ox"] + it["rx1"] / 2)
            top, bottom = d["frame"][0], d["frame"][1]
            H, W = g.shape
            st = g[top:bottom + 1, max(0, x0):min(W, x1)]
            if st.shape[0] <= 80:
                s = st
            else:
                s = st[29:-24, :]
            if s.size == 0:
                fail += 1; continue
            rp = (s < INK).sum(axis=1)
            nz = np.where(rp > 0)[0]
            if len(nz) == 0:
                fail += 1; continue
            s = s[nz.min():nz.max() + 1, :]
            aa, bb = cells[cell]
            aa = max(0, min(aa, s.shape[0] - 1)); bb = max(aa + 1, min(bb, s.shape[0]))
            band = s[aa:bb, :]
            # 墨迹修正（格带与字形有相位偏移）
            mm = band < INK
            if mm.sum() < 20:
                fail += 1; continue
            ys = np.where(mm.sum(axis=1) > 0)[0]
            if len(ys) == 0:
                fail += 1; continue
            band = band[ys.min():ys.max() + 1, :]
            xs = np.where(band < INK)[1]
            if len(xs) == 0:
                fail += 1; continue
            band = band[:, max(0, xs.min() - 4):min(band.shape[1], xs.max() + 5)]
            # 横排：单字（直立）横排拼接
            gl = np.array(Image.fromarray(band).convert("L"))
            tiles = [gl]
            gap = max(4, gl.shape[0] // 14)
            canvas = np.full((gl.shape[0], gl.shape[1] * 3 + gap * 4), 255, np.uint8)
            canvas[:, gap:gap + gl.shape[1]] = gl
            im = Image.fromarray(canvas).convert("RGB")
            dr = ImageDraw.Draw(im)
            dr.rectangle([gap - 2, 0, gap + gl.shape[1] + 1, im.height - 1], outline=(225, 0, 0), width=3)
            W2 = 300
            im2 = im.resize((W2, max(1, int(im.height * W2 / im.width))), Image.LANCZOS)
            ct = r["coltext"]
            seq = ct[max(0, off - 5):off] + "【" + (ct[off:off + 1] if off < len(ct) else "?") + "】" + ct[off + 1:off + 6]
            top_im = Image.new("RGB", (W2, 22), (255, 238, 210))
            d3 = ImageDraw.Draw(top_im)
            d3.text((3, 2), seq[:int(W2 / 11)], fill=(150, 20, 20), font=font(15))
            full = Image.new("RGB", (W2, im2.height + 22), 255)
            full.paste(top_im, (0, 0)); full.paste(im2, (0, 22))
            full.save(os.path.join(OUT, "z_%05d.png" % N))
            ok += 1
        except Exception:
            fail += 1
    print("裁图成功 %d，失败 %d" % (ok, fail))


if __name__ == "__main__":
    main()
