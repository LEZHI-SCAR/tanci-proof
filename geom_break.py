"""从 ocr_conf 的栏框出发，提取每栏的「留白句读单元」。

关键：原书无圈点句读，但**字间留白**标记了韵文/散文的分句。
本脚本：
  1. 用 ocr_conf 的栏框坐标裁出栏条带（scale 4.0）
  2. 墨迹列投影 -> 单字段
  3. 段间间隙做双峰阈值切分 -> 句读单元
  4. 单元字数 = 单元宽度 / 平均字宽（整数化）
  5. 输出每页 JSON：columns -> list of {nchars, txt, x0, x1}
     txt 由 OCR 文本按宽度比例切分得到。
"""
import os, sys, json, re
import numpy as np
import cv2
import pypdfium2 as pdfium

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PDF = r"D:\文稿夹\新书\繡像筆生花-邱心如.pdf"
OUT = os.path.join(BASE, "geom")
os.makedirs(OUT, exist_ok=True)
CONF_SCALE = 2.4
WORK_SCALE = 4.0


def ink_runs(prof):
    runs = []
    inrun = False
    for i, v in enumerate(prof):
        if v > 0 and not inrun:
            s = i; inrun = True
        elif v == 0 and inrun:
            runs.append((s, i)); inrun = False
    if inrun:
        runs.append((s, len(prof)))
    return runs


class PageRender:
    _pdf = None
    _cache = {}

    @classmethod
    def get(cls, page_no):
        if page_no in cls._cache:
            return cls._cache[page_no]
        if cls._pdf is None:
            cls._pdf = pdfium.PdfDocument(PDF)
        pil = cls._pdf[page_no - 1].render(scale=WORK_SCALE).to_pil().convert("L")
        rot = np.array(pil.rotate(90, expand=True))
        if len(cls._cache) > 3:
            cls._cache.pop(next(iter(cls._cache)))
        cls._cache[page_no] = rot
        return rot


def column_units(strip, gap_ratio=2.4, min_gap=12):
    """strip: 灰度栏条带（长轴 = x）。返回 [(x0, x1, nchars)]"""
    if strip.shape[1] >= strip.shape[0]:
        prof = (strip < 150).sum(axis=0)
    else:
        prof = (strip < 150).sum(axis=1)
    runs = ink_runs(prof)
    if len(runs) < 2:
        return []
    gaps = np.array([runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)], dtype=float)
    med = float(np.median(gaps))
    thr = max(min_gap, med * gap_ratio)
    units = []
    st = runs[0][0]
    for i, g in enumerate(gaps):
        if g >= thr:
            units.append((st, runs[i][1]))
            st = runs[i + 1][0]
    units.append((st, runs[-1][1]))
    # 字数估算：平均字宽 = 总宽 / 总段数（段数≈字数）
    total_runs = len(runs)
    out = []
    for x0, x1 in units:
        w = x1 - x0
        n = max(1, int(round(w / (runs[-1][1] - runs[0][0]) * total_runs)))
        out.append((x0, x1, n))
    return out


def split_text_by_units(text, units, total_runs):
    """把 OCR 文本按单元宽度比例切分到各单元。"""
    if not units:
        return []
    wsum = sum(u[1] - u[0] for u in units)
    txt = [c for c in text if not c.isspace()]
    res = []
    pos = 0
    for i, (x0, x1, n) in enumerate(units):
        if i == len(units) - 1:
            seg = txt[pos:]
        else:
            frac = (x1 - x0) / wsum
            cnt = max(1, int(round(len(txt) * frac)))
            seg = txt[pos:pos + cnt]
            pos += cnt
        res.append({"txt": "".join(seg), "x0": x0, "x1": x1, "n": len(seg)})
    return res


def process_page(page_no, gap_ratio=2.4):
    cf = os.path.join(BASE, "ocr_conf", f"p{page_no:04d}.json")
    if not os.path.exists(cf):
        return None
    d = json.load(open(cf, encoding="utf-8"))
    rot = PageRender.get(page_no)
    H, W = rot.shape
    k = WORK_SCALE / CONF_SCALE
    cols = []
    for it in d.get("items", []):
        text = it.get("text", "")
        if not text.strip():
            continue
        x0 = max(0, int(it["rx0"] * k)); x1 = min(W, int(it["rx1"] * k))
        y0 = max(0, int(it["ry0"] * k)); y1 = min(H, int(it["ry1"] * k))
        if x1 - x0 < 10 or y1 - y0 < 5:
            continue
        strip = rot[y0:y1, x0:x1]
        units = column_units(strip, gap_ratio)
        if not units:
            continue
        segs = split_text_by_units(text, units, len(units))
        cols.append({"text": text, "score": it.get("score"), "units": segs})
    return {"page": page_no, "cols": cols}


def main():
    pages = [int(x) for x in sys.argv[1:]] or [100]
    from collections import Counter
    lens = Counter()
    for p in pages:
        r = process_page(p)
        if not r:
            print(f"page {p}: 无数据"); continue
        print(f"\n=== PAGE {p} ({len(r['cols'])} 栏) ===")
        for ci, c in enumerate(r["cols"][:4]):
            print(f" 栏{ci}: " + " | ".join(f"{u['txt']}({u['n']})" for u in c["units"]))
            lens.update(u["n"] for u in c["units"])
        json.dump(r, open(os.path.join(OUT, f"p{p:04d}.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("\n单元字数分布 top20:", lens.most_common(20))


if __name__ == "__main__":
    main()
