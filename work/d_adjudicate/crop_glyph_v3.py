# -*- coding: utf-8 -*-
"""
D-⑮：歧义字证据图 v3 —— 「格带中心 → 最近墨迹段」精确定位

**问题**：v2 用 cells[cell] 的格带裁字，框住了完整字但**系统性偏移 2~3 字**
（格带是 FFT 等距网格，与真实字形有相位偏移）。

**正解**：
  ① 该栏按**墨迹**切出所有字段（jie_recognize.split_cells）
  ② 每个字序 txt_pos 的格带中心 = (cells[m[tp]][0]+cells[m[tp]][1])/2
  ③ 找**最近的墨迹段** ⇒ 该字序对应的真实字段
  ④ 目标字序 off ⇒ 目标墨迹段 ⇒ 精确裁出该字
（不要求段数 == 字数：标点/空白会占段）

产出：glyph_crops/z_<rec_pos>.png
  横排单字（直立）+ 目标字红框 + 顶部栏文字序列（目标字【】高亮）
"""
import csv, json, os, re, sys, collections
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
    cm = collections.defaultdict(dict)
    with open(CELLMAP, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["page"] == "page":
                continue
            cm[(int(r["page"]), int(r["col"]))][int(r["txt_pos"])] = int(r["cell_idx"])
    return cm


def main():
    sys.path.insert(0, BASE)
    import jie_recognize as JR
    os.makedirs(OUT, exist_ok=True)
    rows = list(csv.DictReader(open(LOC, encoding="utf-8"), delimiter="\t"))
    cm = load_cellmap()
    jc, ic, segcache = {}, {}, {}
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
            if off not in m or m[off] >= len(cells):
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
            key = (page, col)
            if key not in segcache:
                segcache[key] = JR.split_cells(s)
            segs = segcache[key]
            if not segs:
                fail += 1; continue
            segc = [(a + b) / 2.0 for a, b in segs]
            # 目标字序 off ⇒ 其格带中心 ⇒ 最近墨迹段
            cc = m[off]
            aa, bb = cells[cc]
            gc = (aa + bb) / 2.0
            bi = min(range(len(segs)), key=lambda i: abs(segc[i] - gc))
            sa, sb = segs[bi]
            band = s[sa:sb, :]
            mm = band < INK
            if mm.sum() < 20:
                fail += 1; continue
            ys = np.where(mm.sum(axis=1) > 0)[0]
            xs = np.where(mm.sum(axis=0) > 0)[0]
            if len(ys) == 0 or len(xs) == 0:
                fail += 1; continue
            band = band[ys.min():ys.max() + 1, max(0, xs.min() - 4):min(band.shape[1], xs.max() + 5)]
            gl = np.array(Image.fromarray(band).convert("L"))
            gap = max(4, gl.shape[0] // 14)
            canvas = np.full((gl.shape[0], gl.shape[1] + 2 * gap), 255, np.uint8)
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
