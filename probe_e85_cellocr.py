# -*- coding: utf-8 -*-
"""E-85：《金魚緣》《子虛記》**栏心定位 + 字格切分 + 逐格识别**（修正 det 框跨列问题）。

E-84 实测的三个事实：
  1) det 段是**竖排的一整列**（纵向墨行数 = 识别字数 ⇒ det 切对了列），
     但 det 的**框宽包含相邻列**（实测 281px ≈ 4 列，横向投影主峰在框中央）；
  2) `jie_grid.split_cells` 对本版式不适用（手写体 pitch 估计错 ⇒ 格内含多字）；
  3) rec 把整列当一条文本行 ⇒ 只认出 5~20 字（覆盖率仅 36.5%）。

本脚本（正确口径）：
  1) det 框 → **横向投影找列心**（墨量峰，剔除邻列）⇒ 得到**窄列带**；
  2) 窄列带内 → **纵向投影切字格**（墨行间隔即字界）；
  3) 逐字格 → rec 批量识别 ⇒ 完整列文本。

用法（副环境）：
  python probe_e85_cellocr.py --spec jinyuan_ms --pages 11,20,35 --limit-cols 4
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter

import cv2
import numpy as np
from PIL import Image

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
from probe_e83_cellocr import cluster_columns  # noqa: E402

HAN = re.compile(r"[\u4e00-\u9fff]")
SPECS = {
    "jinyuan_ms": dict(img=os.path.join(BASE, "books", "jinyuan_ms", "img"),
                       rows="ocr_row"),
    "zixuji_ms": dict(img=os.path.join(BASE, "books", "zixuji_ms", "img"),
                      rows="ocr_row_fb"),
}
INK = 150


def runs_of(prof, min_val=0, gap=1):
    """把 0/非0 投影切成区间列表。"""
    out = []
    st = None
    for i, v in enumerate(prof):
        if v > min_val and st is None:
            st = i
        elif v <= min_val and st is not None:
            out.append((st, i))
            st = None
    if st is not None:
        out.append((st, len(prof)))
    return out


def find_col_centers(seg, min_peak_ratio=0.35):
    """横向投影找列心：返回 [(x_start, x_end)] 窄列带。

    思路：竖排一列在横向投影上是一个**高峰**（该列的笔画集中），
    而列间是低谷。用「平滑 + 峰检测」取显著峰。
    """
    H, W = seg.shape
    prof = (seg < INK).sum(axis=0).astype(np.float32)
    if prof.max() <= 0:
        return []
    # 平滑（消除单字内的笔画间隙）
    k = max(3, W // 40 | 1)
    ker = np.ones(k) / k
    sm = np.convolve(prof, ker, mode="same")
    thr = sm.max() * min_peak_ratio
    # 峰：局部极大且高于阈值
    peaks = []
    i = 1
    while i < len(sm) - 1:
        if sm[i] >= sm[i - 1] and sm[i] > sm[i + 1] and sm[i] > thr:
            # 向两侧扩展到半高
            half = sm[i] / 2.0
            l = i
            while l > 0 and sm[l] > half:
                l -= 1
            r = i
            while r < len(sm) - 1 and sm[r] > half:
                r += 1
            peaks.append((l, r, float(sm[i])))
            i = r
        else:
            i += 1
    return peaks


def cut_cells_vertical(strip, min_h=12):
    """窄列带内按纵向投影切字格。"""
    prof = (strip < INK).sum(axis=1)
    rs = runs_of(prof)
    # 合并过近的区间（同一字被笔画断开）
    merged = []
    for a, b in rs:
        if merged and a - merged[-1][1] < 4:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    cells = []
    for i, (a, b) in enumerate(merged):
        if b - a < min_h:
            continue
        # 若某段过长（>2.2 倍中位高），按均分再切
        cells.append((a, b))
    if not cells:
        return []
    hs = sorted(b - a for a, b in cells)
    med = hs[len(hs) // 2]
    out = []
    for a, b in cells:
        if b - a > med * 2.2:
            n = int(round((b - a) / float(med)))
            step = (b - a) / float(n)
            for k in range(n):
                out.append((int(a + k * step), int(a + (k + 1) * step)))
        else:
            out.append((a, b))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="jinyuan_ms")
    ap.add_argument("--pages", default="11,20,35")
    ap.add_argument("--limit-cols", type=int, default=4)
    ap.add_argument("--dump-dir", default=os.path.join(BASE, "work", "e85_cells"))
    ap.add_argument("--out", default=os.path.join(BASE, "work", "e85_sample.json"))
    a = ap.parse_args()
    cfg = SPECS[a.spec]
    os.makedirs(a.dump_dir, exist_ok=True)

    from rapidocr_onnxruntime import RapidOCR
    MDIR = os.path.join(BASE, "models")
    eng = RapidOCR(
        det_model_path=os.path.join(MDIR, "ch_PP-OCRv4_det_infer.onnx"),
        rec_model_path=os.path.join(MDIR, "ch_PP-OCRv4_rec_infer.onnx"),
    )
    rec = eng.text_recognizer
    rec.rec_batch_num = 8

    pages = [int(x) for x in a.pages.split(",") if x]
    out_pages = []
    t_all = time.time()
    for pg in pages:
        base = os.path.join(BASE, "books", a.spec, cfg["rows"])
        fn = os.path.join(base, "p%04d.json" % pg)
        if not os.path.exists(fn):
            continue
        its = json.load(open(fn, encoding="utf-8")).get("items", [])
        png = os.path.join(cfg["img"], "p%05d.png" % pg)
        if not os.path.exists(png):
            png = os.path.join(cfg["img"], "p%04d.png" % pg)
        if not os.path.exists(png):
            continue
        g = np.array(Image.open(png).convert("L"))
        cols = cluster_columns(its)
        cols = [sorted(c, key=lambda i: i["cy"]) for c in cols]
        print("p%d：%d 段 → %d 栏" % (pg, len(its), len(cols)), flush=True)
        pcols = []
        for ci, c in enumerate(cols[:a.limit_cols]):
            x0 = int(min(i["x0"] for i in c)); x1 = int(max(i["x1"] for i in c))
            y0 = int(min(i["y0"] for i in c)); y1 = int(max(i["y1"] for i in c))
            seg = g[y0:y1, x0:x1]
            if seg.size == 0:
                continue
            peaks = find_col_centers(seg)
            if not peaks:
                continue
            # 取墨量最大的峰作为主列（其余峰是邻列，另行处理）
            # ★ **等分字格**（不做峰检测）：det 段高 ÷ 已知字数 = 字距；
            #   横向取「框心 ± 字宽/2」的窄带（竖排字近方形，字宽≈字距）
            n_han = sum(len(HAN.findall(i.get("text", ""))) for i in c)
            seg_h = seg.shape[0]
            if n_han < 2 or seg_h < 40:
                continue
            pitch = seg_h / float(n_han)
            W = seg.shape[1]
            half = int(pitch * 0.62)
            cx = W // 2
            cl = max(0, cx - half); cr = min(W, cx + half)
            strip = seg[:, cl:cr]
            cells_all, crops = [], []
            for k in range(n_han):
                ca = int(round(k * pitch)); cb = int(round((k + 1) * pitch))
                if cb - ca < 10:
                    continue
                cc = strip[ca:cb, :]
                if cc.size == 0 or (cc < INK).mean() < 0.02:
                    continue
                crops.append(cv2.cvtColor(cc, cv2.COLOR_GRAY2BGR))
                cells_all.append((cl, ca, cr, cb))
            if not crops:
                continue
            try:
                res = rec(crops)
                if isinstance(res, tuple):
                    res = res[0]
                txt = "".join((r[0] if r else "") for r in res)
            except Exception as e:
                print("   ★ 识别异常 %r" % (e,), flush=True)
                continue
            han = "".join(HAN.findall(txt))
            pcols.append(dict(col=ci, n_cells=len(crops),
                              text=han, box=(x0, x1, y0, y1),
                              n_peaks=0))
            print("   栏%-2d 格%3d 字%3d 「%s」"
                  % (ci, len(crops), len(han), han[:34]), flush=True)
            for k, (cl, ca, cr, cb) in enumerate(cells_all[:8]):
                Image.fromarray(seg[ca:cb, cl:cr]).save(os.path.join(
                    a.dump_dir, "p%04d_c%02d_g%02d.png" % (pg, ci, k)))
        out_pages.append(dict(page=pg, n_cols=len(cols), cols=pcols))
    json.dump(out_pages, open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("-> %s（%.0fs）" % (a.out, time.time() - t_all))


if __name__ == "__main__":
    main()
