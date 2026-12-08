# -*- coding: utf-8 -*-
"""
D-⑰ 玉釧緣歧义字证据图重裁（修正 zoom_all 的红框偏移）

═══ 为什么重裁 ═══
`zoom_all` 的红框位置来自 `_cells`（FFT 等距格带），而格带与真实字形**错半格～数格**
（D-④ 记录的老问题）。抽样目视：红框常偏 2–3 字。
★ **错图比没图更糟** ⇒ 重裁。

═══ 定位口径（与金魚緣一致：OCR 栏文本 + 字序）═══
1. rec_pos → (page, col)（`ycy_refs_fixed.npz`）
2. 该栏 OCR 文本 `ct` ⇒ 目标字在栏内的**字序**（用 ctx 里的字在 ct 中定位）
3. 栏的竖直范围 (oy, ry1) ⇒ 按字序**均分**定位目标字的 y 区间
4. 横向取栏的 x 范围（`_x0`..`_x1`）
5. 画红框 + 顶部标注「字形 → s2t」

均分法在金魚緣上已用「等分线诊断图」目视验证**逐字对齐**（听/敢/言/天/子/不）。
"""
import os
import re
import csv
import json
import glob
import sys
import collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PACK = os.path.join(BASE, "work", "d_adjudicate")
sys.path.insert(0, PACK)
import ambig_rule
import opencc
import numpy as np
from PIL import Image, ImageDraw, ImageFont

AMBIG, _ = ambig_rule.build_ambig()
cc = opencc.OpenCC("s2t")
HANCH = set(chr(c) for c in range(0x4E00, 0xA000))

OCR = os.path.join(BASE, "books", "yuchuanyuan_ft", "ocr")
IMG = os.path.join(BASE, "books", "yuchuanyuan_ft", "img", "s100")
OUT = os.path.join(PACK, "packs", "yuchuanyuan", "zoom")
Tsv = os.path.join(PACK, "items.tsv")


def main():
    os.makedirs(OUT, exist_ok=True)
    z = np.load(os.path.join(BASE, "work", "ycy_refs_fixed.npz"))
    fpage, fcol, fcell = z["page"], z["col"], z["cell"]

    rows = list(csv.DictReader(open(Tsv, encoding="utf-8"), delimiter="\t"))
    amb = [r for r in rows if r["dc"] in AMBIG]
    print("  裁决包歧义字 %d 条" % len(amb))

    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 24)
    ocr_cache = {}
    page_cache = {}
    out = []
    ok = miss = 0
    for n, r in enumerate(amb):
        rp = int(r["rec_pos"])
        if rp >= len(fpage):
            miss += 1
            continue
        pg, col = int(fpage[rp]), int(fcol[rp])
        if pg not in ocr_cache:
            p = os.path.join(OCR, "p%04d.json" % pg)
            if not os.path.exists(p):
                ocr_cache[pg] = None
            else:
                d = json.load(open(p, encoding="utf-8"))
                cols = sorted(d.get("items", []), key=lambda x: -x["ox"])
                ocr_cache[pg] = (cols, d.get("frame"))
        got = ocr_cache.get(pg)
        if not got:
            miss += 1
            continue
        cols, frame = got
        if col >= len(cols):
            miss += 1
            continue
        it = cols[col]
        ct = it.get("text", "")
        # 目标字在栏内的字序
        k = ct.find(r["dc"])
        if k < 0:
            miss += 1
            continue
        # 该栏的汉字序列（去掉标点，保留顺序）
        # ★★ 关键修正②：栏文本**含标点**（，、），而每个字符（含标点）都占一格！
        #   ⇒ 均分必须按「总字符数」与「总字符序号」，不能只数汉字
        ki = k + 1              # 目标字在总字符序列中的序号（1-based）
        n_han = len(ct)         # 总字符数（含标点）
        # 竖直范围
        if frame:
            top, bottom = frame[0], frame[1]
        else:
            top, bottom = 0, 100000
        oy = it.get("oy")
        ry1 = it.get("ry1")
        if oy is None or ry1 is None:
            y0 = top
            y1 = bottom
        else:
            y0 = int(oy)
            y1 = int(ry1)
        # 均分定位
        span = (y1 - y0) / max(1, n_han)
        cy0 = int(y0 + (ki - 1) * span)
        cy1 = int(y0 + ki * span)
        # 横向
        x0 = it.get("_x0")
        x1 = it.get("_x1")
        if x0 is None:
            x0 = int(it["ox"] - it["rx1"] / 2)
            x1 = int(it["ox"] + it["rx1"] / 2)
        # 页图
        if pg not in page_cache:
            fp = os.path.join(IMG, "p%05d.png" % pg)
            page_cache[pg] = Image.open(fp).convert("L") if os.path.exists(fp) else None
            if len(page_cache) > 12:
                page_cache.pop(next(iter(page_cache)))
        im = page_cache.get(pg)
        if im is None:
            miss += 1
            continue
        # ★ 裁**整栏**（刻本栏内字距几乎为 0，��迹连片 ⇒ 无法可靠切分单字）
        #   ⇒ 改成「整栏图 + 顶部上下文序列标注（目标字高亮）」
        ry0 = max(0, int(y0))
        ry1c = min(im.height, int(y1))

        # ★★ 关键修正：检测框 (oy,ry1) 含**上下空白** ⇒ 直接均分会累积偏移约 1 字。
        #   ⇒ 先在栏内求**真实墨迹上下界**，再在墨迹范围内均分。
        _reg = np.array(im.crop((max(0, int(x0)), ry0, min(im.width, int(x1)), ry1c)).convert("L"))
        if _reg.size:
            _rows = (_reg < 150).sum(axis=1)
            _nz = np.where(_rows > 0)[0]
            if len(_nz):
                m0 = ry0 + int(_nz[0])
                m1 = ry0 + int(_nz[-1]) + 1
                if m1 > m0:
                    span = (m1 - m0) / max(1, n_han)
                    cy0 = int(m0 + (ki - 1) * span)
                    cy1 = int(m0 + ki * span)
        rx0 = max(0, int(x0) - 4)
        rx1c = min(im.width, int(x1) + 4)
        if ry1c <= ry0 or rx1c <= rx0:
            miss += 1
            continue
        # ★★ D-⑰b：改成「以目标字为中心的窗口」而不是整栏
        #   原整栏图 214x938 ⇒ 用户要滚动很久才能找到红框；且红框可能偏 1 字时，
        #   整栏里根本无从辨认哪个是目标字。
        #   窗口取目标字上下各 PAD 个字格 ⇒ 红框落在画面中部，上下文字可直接读出，
        #   即使红框偏 1 字，也能靠前后文当场判定。
        PAD = 7
        wy0 = int(cy0 - PAD * span)
        wy1 = int(cy1 + PAD * span)
        if wy0 < ry0: wy0 = ry0
        if wy1 > ry1c: wy1 = ry1c
        MINH = int(span * 12)          # 至少 12 格高（避免目标在栏首尾时窗口过窄）
        if wy1 - wy0 < MINH:
            extra = (MINH - (wy1 - wy0)) // 2
            wy0 = max(ry0, wy0 - extra)
            wy1 = min(ry1c, wy0 + MINH)
            if wy1 - wy0 < MINH:
                wy1 = min(ry1c, wy0 + MINH)
        crop = im.crop((rx0, wy0, rx1c, wy1)).convert("RGB")
        by0 = max(0, cy0 - wy0)
        by1 = min(crop.height - 1, cy1 - wy0)
        dr = ImageDraw.Draw(crop)
        dr.rectangle([0, by0, crop.width - 1, by1],
                     outline=(220, 0, 0), width=max(2, int(span * 0.14)))
        # ★ 顶部：上下文序列（目标字高亮）—— **按图宽自动折行**，避免文字重叠
        ctx = r.get("ctx_k", "")
        dc = r["dc"]
        k = ctx.find(dc)
        fseq = ImageFont.truetype(r"C://Windows//Fonts//msyh.ttc", 15)
        # 取目标字前后各 10 字（更短 ⇒ 更易读）
        if k >= 0:
            seq = ctx[max(0, k - 10):k] + "【" + dc + "】" + ctx[k + 1:k + 11]
        else:
            seq = ctx[:21]
        CW = 15
        per = max(4, (crop.width - 6) // CW)
        lines = [seq[i:i + per] for i in range(0, len(seq), per)]
        TOPH = 6 + 20 * len(lines)
        top_img = Image.new("RGB", (crop.width, TOPH), (255, 245, 225))
        dt = ImageDraw.Draw(top_img)
        # 记录目标字在折行后的位置
        tgt_pos = None
        flat_i = 0
        for li, ln in enumerate(lines):
            x = 3
            for ch in ln:
                if ch == "【":
                    flat_i += 1
                    x += CW
                    continue
                if ch == "】":
                    flat_i += 1
                    x += CW
                    continue
                if ch == dc and flat_i == (k - max(0, k - 10)) :
                    tgt_pos = (x, li)
                dt.text((x, 4 + li * 20), ch, fill=(90, 70, 40), font=fseq)
                x += CW
                flat_i += 1
        # 目标字红框
        if tgt_pos:
            tx, tl = tgt_pos
            dt.rectangle([tx - 2, 2 + tl * 20, tx + CW - 2, 19 + tl * 20],
                         outline=(200, 40, 40), width=2)
        full = Image.new("RGB", (crop.width, crop.height + TOPH), 255)
        full.paste(top_img, (0, 0))
        full.paste(crop, (0, TOPH))
        full.save(os.path.join(OUT, "z_%05d.png" % n))
        out.append(dict(id=n, item_id=r["id"], rec_pos=rp, page=pg, col=col,
                        cell=int(fcell[rp]), glyph=r["dc"], s2t=cc.convert(r["dc"]),
                        kb=r.get("nc", ""), ctx=r.get("ctx_k", ""),
                        zoom="packs/yuchuanyuan/zoom/z_%05d.png" % n))
        ok += 1

    cols = ["id", "item_id", "rec_pos", "page", "col", "cell", "glyph", "s2t",
            "kb", "ctx", "zoom"]
    with open(os.path.join(PACK, "packs", "yuchuanyuan", "items.tsv"),
              "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in out:
            w.writerow(r)
    print("  成功 %d｜失败 %d → %s" % (ok, miss, OUT))


if __name__ == "__main__":
    main()
