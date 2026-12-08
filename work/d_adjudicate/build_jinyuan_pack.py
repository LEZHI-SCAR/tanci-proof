# -*- coding: utf-8 -*-
"""
D-⑰ 金鱼缘《金魚全傳》单源校字裁决包 —— 生成器

═══ 为什么需要它 ═══
《金魚緣》**只有抄本一个底本**（`金魚緣十卷.抄本.*.pdf` 8 册，583 页），
没有整理本可对 ⇒ **做不了双源校记**，只能**单源校字**：靠看图定讹字。

═══ 校什么 ═══
正文 170,115 字里有 **2,663 处歧义字**（103 种字形），
且**全部是简体误识**（OCR 把繁体读成了简体）：
  云305 听153 与151 里148 于135 万103 后99 几92 征81 群80 …
⇒ 每一处都要看图确认刻本刻的是哪个字形。

═══ 判定语义（★ 与玉钏缘主裁决包不同）═══
  A = 刻本真形保留（刻的就是这个俗体/简体形，如「云」）
  B = OCR 误识应还原（刻的是繁体形，如「雲」）
  U = 看不清
★ 主裁决包是「刻本 vs 整理本」，这里是「刻本字形 vs 繁体规范形」。

═══ 定位链 ═══
  正文行 ◇P0002◇ … → ocr_row/p0002.json 的 items（每 item 是一段带坐标的行）
  → item 内按字数比例切 x 区间 → 裁图（红框标出目标字）
"""
import os
import re
import sys
import json
import glob
import csv
import argparse
import collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "work", "d_adjudicate"))

import opencc
import ambig_rule
from PIL import Image, ImageDraw, ImageFont

AMBIG, _ = ambig_rule.build_ambig()
cc = opencc.OpenCC("s2t")

TEXT = os.path.join(BASE, "work", "jinyuan_ms_text.txt")
OCR_ROW = os.path.join(BASE, "books", "jinyuan_ms", "ocr_row")
IMGDIR = os.path.join(BASE, "books", "jinyuan_ms", "img")
OUT = os.path.join(BASE, "work", "d_adjudicate")
PACK = os.path.join(OUT, "packs", "jinyuan")

HAN = re.compile(r"[一-鿿]")
HANCH = set(chr(c) for c in range(0x4E00, 0xA000))   # 汉字字符集（CJK 统一表意文字）


def load_pages():
    """正文 → {页号: 文字}（去掉页标记与方括号注释）"""
    pages = {}
    for ln in open(TEXT, encoding="utf-8"):
        ln = ln.strip()
        if not ln:
            continue
        m = re.match(r"◇P(\d+)◇\s*(.*)", ln)
        if not m:
            continue
        body = re.sub(r"\[[^\]]*\]", "", m.group(2))
        pages[int(m.group(1))] = body
    return pages


def load_ocr_rows():
    """ocr_row → {页号: [items]}"""
    out = {}
    for p in sorted(glob.glob(os.path.join(OCR_ROW, "*.json"))):
        try:
            j = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        pg = j.get("page")
        if pg is None:
            continue
        out[int(pg)] = j.get("items", [])
    return out


def build_positions(pages, ocr):
    """产出 [(页号, 歧义字, 字在页内的序号, 所属item序号, item内字序, 上下文)]"""
    rows = []
    for pg in sorted(pages):
        body = pages[pg]
        items = ocr.get(pg, [])
        # item 文本拼接应等于 body（去掉页标记后）
        cat = "".join(it.get("text", "") for it in items)
        # 页内歧义字位置（按 body 的字序）
        han_pos = [(i, ch) for i, ch in enumerate(body) if ch in AMBIG]
        if not han_pos:
            continue
        # 建立 body 字序 → item 内字序 的映射
        # （cat 与 body 可能不完全一致，按最长公共前缀对齐；保守起见用逐字符推进）
        # 简化：把 cat 与 body 各自切成汉字序列，逐位对应（实测二者一致）
        b_han = [ch for ch in body if ch in HANCH]
        c_han = [ch for ch in cat if ch in HANCH]
        # 定位每个 body 汉字在 cat 中的位置：贪心前进匹配
        mapping = {}          # body 汉字序 -> cat 汉字序
        j = 0
        for i, ch in enumerate(b_han):
            while j < len(c_han) and c_han[j] != ch:
                j += 1
            if j < len(c_han):
                mapping[i] = j
                j += 1
        # item 的字符区间（cat 汉字序 -> item 序号/ item 内序）
        item_span = []       # (item序号, 该 item 的 cat 起止)
        pos = 0
        for k, it in enumerate(items):
            t = it.get("text", "")
            n = len([ch for ch in t if ch in HANCH])
            item_span.append((k, pos, pos + n))
            pos += n
        for i, ch in enumerate(b_han):
            if ch not in AMBIG:
                continue
            cj = mapping.get(i)
            if cj is None:
                continue
            # 找所属 item
            for k, a, b in item_span:
                if a <= cj < b:
                    break
            else:
                continue
            s, e = max(0, i - 10), min(len(b_han), i + 11)
            # ★ rec_pos 用**全局唯一**形式「页*10000+页内字序」
            #   （body_pos 是页内字序，跨页会撞车 ⇒ 判定键会互相覆盖）
            rows.append(dict(
                page=pg, glyph=ch, s2t=cc.convert(ch),
                item=k, item_pos=cj - item_span[k][1],
                body_pos=i,
                gpos=pg * 10000 + i,
                ctx="".join(b_han[s:e]),
            ))
    return rows


def crop_evidence(rows, out_dir, span_px=None):
    """裁图：按 item 的 x 区间 + item 内字序比例，切出目标字并画红框"""
    os.makedirs(out_dir, exist_ok=True)
    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 26)
    ok = miss = 0
    pages_img = {}
    for idx, r in enumerate(rows):
        # ★ 全局唯一 id：页内 id 会重复（每页都从 0/1 开始）⇒ 必须用全局序号
        r["id"] = idx          # ★ 全局唯一 id（页内 id 会重复）
        p = r["page"]
        if p not in pages_img:
            fp = os.path.join(IMGDIR, "p%05d.png" % p)
            pages_img[p] = Image.open(fp).convert("L") if os.path.exists(fp) else None
            if len(pages_img) > 24:
                pages_img.pop(next(iter(pages_img)))
        im = pages_img.get(p)
        if im is None:
            miss += 1
            continue
        it = r["item"]
        items = OCR_ROW_CACHE.get(p, [])
        if it >= len(items):
            miss += 1
            continue
        d = items[it]
        x0, x1 = int(d["x0"]), int(d["x1"])
        y0, y1 = int(d["y0"]), int(d["y1"])
        txt = d.get("text", "")
        han_in = [ch for ch in txt if ch in HANCH]
        n = max(1, len(han_in))
        # ★★ 方向判断：**高 > 宽 ⇒ 竖排（字沿 y 排列）；宽 > 高 ⇒ 横排（字沿 x）**
        vertical = (y1 - y0) > (x1 - x0)
        pos = r["item_pos"]                       # 目标字在本 item 内的字序
        if vertical:
            span = (y1 - y0) / n
            cy0 = int(y0 + pos * span)
            cy1 = int(cy0 + span)
            # 裁剪：整栏宽 × 目标字高
            pad = int(span * 0.28)
            cx0 = max(0, x0 - 6); cx1 = min(im.width, x1 + 6)
            ry0 = max(0, cy0 - pad); ry1 = min(im.height, cy1 + pad)
            crop = im.crop((cx0, ry0, cx1, ry1)).convert("RGB")
            bx0 = 0
            bx1 = crop.width - 1
            # 红框：目标字在 crop 内的纵向区间
            by0 = max(0, int(cy0 - ry0)); by1 = min(crop.height - 1, int(cy1 - ry0))
            dr = ImageDraw.Draw(crop)
            dr.rectangle([bx0, by0, bx1, by1],
                         outline=(220, 0, 0), width=max(2, int(span * 0.12)))
        else:
            span = (x1 - x0) / n
            cx0 = int(x0 + pos * span)
            cx1 = int(cx0 + span)
            pad = int(span * 0.28)
            ry0 = max(0, y0 - 6); ry1 = min(im.height, y1 + 6)
            rx0 = max(0, cx0 - pad); rx1 = min(im.width, cx1 + pad)
            crop = im.crop((rx0, ry0, rx1, ry1)).convert("RGB")
            by0 = 0; by1 = crop.height - 1
            bx0 = max(0, int(cx0 - rx0)); bx1 = max(bx0 + 1, min(crop.width - 1, int(cx1 - rx0)))
            dr = ImageDraw.Draw(crop)
            dr.rectangle([bx0, by0, bx1, by1],
                         outline=(220, 0, 0), width=max(2, int(span * 0.12)))
        # 顶部标注：glyph → s2t
        top = Image.new("RGB", (crop.width, 34), (255, 238, 210))
        ImageDraw.Draw(top).text((4, 3), "%s → %s" % (r["glyph"], r["s2t"]),
                                 fill=(150, 20, 20), font=font)
        full = Image.new("RGB", (crop.width, crop.height + 34), 255)
        full.paste(top, (0, 0))
        full.paste(crop, (0, 34))
        full.save(os.path.join(out_dir, "z_%05d.png" % idx))
        r["zoom"] = "packs/jinyuan/zoom/z_%05d.png" % idx
        ok += 1
    return ok, miss


OCR_ROW_CACHE = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=PACK)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    zdir = os.path.join(a.out, "zoom")
    os.makedirs(zdir, exist_ok=True)

    print("[1/4] 读正文 …", flush=True)
    pages = load_pages()
    print("      %d 页" % len(pages))

    print("[2/4] 读 OCR 行坐标 …", flush=True)
    global OCR_ROW_CACHE
    OCR_ROW_CACHE = load_ocr_rows()
    print("      %d 页" % len(OCR_ROW_CACHE))

    print("[3/4] 定位歧义字 …", flush=True)
    rows = build_positions(pages, OCR_ROW_CACHE)
    print("      %d 处（%d 种字形）" % (len(rows), len(set(r["glyph"] for r in rows))))

    print("[4/4] 裁证据图 …", flush=True)
    ok, miss = crop_evidence(rows, zdir)
    print("      成功 %d｜失败 %d" % (ok, miss))

    cols = ["id", "page", "glyph", "s2t", "item", "item_pos", "body_pos", "gpos", "ctx", "zoom"]
    with open(os.path.join(a.out, "items.tsv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("-> %s" % a.out)


if __name__ == "__main__":
    main()
