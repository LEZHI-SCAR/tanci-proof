# -*- coding: utf-8 -*-
"""D-⑮：按「栏内字序」裁歧义字的证据图（连续栏图 + 红框）

定位来源：work/d_adjudicate/glyph_locate.tsv
  N / page / col / off（目标字在栏内的字序）/ nchars（栏字数）
裁法：
  栏图 = 该栏的连续图像（去掉版框）
  目标字 y = (off + 0.5) × 栏高 / 栏字数（等距近似）
  红框 = 该字范围（±0.6 字高），并向左扩 2 字、右扩 2 字给上下文
"""
import csv, json, os, re, collections
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PACK = os.path.join(BASE, "work", "d_adjudicate")
OCR = os.path.join(BASE, "books", "yuchuanyuan_ft", "ocr")
IMG = os.path.join(BASE, "books", "yuchuanyuan_ft", "img", "s100")
LOC = os.path.join(PACK, "glyph_locate.tsv")
OUT = os.path.join(PACK, "glyph_crops")
INK = 150

_font = None


def font(sz=20):
    global _font
    if _font is None:
        for c in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simsun.ttc"):
            if os.path.exists(c):
                try:
                    _font = ImageFont.truetype(c, sz); break
                except Exception:
                    pass
        if _font is None:
            _font = ImageFont.load_default()
    return _font


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = list(csv.DictReader(open(LOC, encoding="utf-8"), delimiter="\t"))
    print("定位记录 %d 条" % len(rows))
    jcache = {}
    icache = {}
    ok = fail = 0
    for r in rows:
        N = int(r["N"]); page = int(r["page"]); col = int(r["col"])
        off = int(r["off"]); nchars = int(r["nchars"])
        try:
            jp = os.path.join(OCR, "p%04d.json" % page)
            ip = os.path.join(IMG, "p%05d.png" % page)
            if page not in jcache:
                jcache[page] = json.load(open(jp, encoding="utf-8"))
                icache[page] = np.array(Image.open(ip).convert("L"))
            d = jcache[page]; g = icache[page]
            cols = sorted(d.get("items", []), key=lambda x: -x["ox"])
            if col >= len(cols):
                fail += 1; continue
            it = cols[col]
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
            # 墨迹上下边界（裁掉空白天地头）
            rp = (s < INK).sum(axis=1)
            nz = np.where(rp > 0)[0]
            if len(nz) == 0:
                fail += 1; continue
            s = s[nz.min():nz.max() + 1, :]
            HH = s.shape[0]
            # 等距定位
            y = int((off + 0.5) / max(1, nchars) * HH)
            ch = max(10, HH // max(1, nchars))
            y0 = max(0, y - int(ch * 0.6)); y1 = min(HH - 1, y + int(ch * 0.6))
            if y1 <= y0:
                fail += 1; continue
            # ★ 旋转 90° ⇒ 竖排变横排，字成一条线，便于与文本序列逐字对应
            seg = s[:, :]
            rot = np.rot90(seg, k=-1)          # (w, h)：竖排上→下 ⇒ 横排左→右
            im = Image.fromarray(rot).convert("RGB")
            # 按栏字数等距，标出目标字在横排图中的 x 区间
            rw = im.width
            xw = max(6, rw // max(1, nchars))
            cx = int((off + 0.5) / max(1, nchars) * rw)
            bx0 = max(0, cx - xw // 2); bx1 = min(rw - 1, cx + xw // 2)
            dr = ImageDraw.Draw(im)
            dr.rectangle([bx0, 0, bx1, im.height - 1], outline=(220, 0, 0), width=3)
            # ★ 只截目标字前后各 5 字（整栏太宽，无法判读）
            WIDE = 5
            cx0 = max(0, bx0 - WIDE * xw)
            cx1 = min(rw, bx1 + WIDE * xw + 1)
            im = im.crop((cx0, 0, cx1, im.height))
            # 上下留白
            pad = 10
            canvas = Image.new("RGB", (im.width, im.height + 2 * pad), 255)
            canvas.paste(im, (0, pad))
            # 放大（保持比例）到高 190
            H2 = 190
            sc = H2 / canvas.height
            canvas = canvas.resize((max(1, int(canvas.width * sc)), H2), Image.LANCZOS)
            # 顶部标注：栏文本序列（目标字高亮）
            ct = r["coltext"]
            seq = ct[max(0, off - 5):off] + "【" + (ct[off:off + 1] if off < len(ct) else "?") + "】" + ct[off + 1:off + 6]
            W2 = canvas.width
            top = Image.new("RGB", (W2, 22), (255, 238, 210))
            d3 = ImageDraw.Draw(top)
            d3.text((3, 2), seq[:int(W2 / 12)], fill=(150, 20, 20), font=font(15))
            full = Image.new("RGB", (W2, canvas.height + 22), 255)
            full.paste(top, (0, 0)); full.paste(canvas, (0, 22))
            full.save(os.path.join(OUT, "z_%05d.png" % N))
            ok += 1
        except Exception:
            fail += 1
    print("裁图成功 %d，失败 %d（输出 %s）" % (ok, fail, OUT))


if __name__ == "__main__":
    main()
