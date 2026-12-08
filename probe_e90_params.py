# -*- coding: utf-8 -*-
"""E-90：《金魚緣》OCR 重建 —— 列心/窄带/pitch 三参数实验。

E-85b 的问题：等分字格用「框心」定位列，但 det 框心**未必落在主列上**
（框宽中位 214px ≈ 1.4 列 ⇒ 框心可能偏到邻列）。
⇒ 本实验在**真实页图**上扫参数，用**人工可读的判据**评估：
   1) 字格切分是否「一格一字」（用格内墨块的连通性/墨量分布判定）；
   2) 识别结果与 det 段原文本的**一致性**（等分字格后重新识别，
      应与原 det 文本高度重合——这是自动化的强判据！）。

★ 判据 2 的妙处：det 段原文本是「已识别」的（虽然只认出部分字），
   新方案若正确，其结果应当是原文本的**超集**（补全了漏字）。
   ⇒ 比较「新结果」与「原文本」的最长公共子序列（LCS）长度，
   以及新结果是否更长。

用法（副环境）：
  python probe_e90_params.py --spec jinyuan_ms --pages 11,20,35,50,80 --sweep
"""
import argparse
import difflib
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
INK = 150
SPECS = {
    "jinyuan_ms": dict(img=os.path.join(BASE, "books", "jinyuan_ms", "img"),
                       rows="ocr_row"),
    "zixuji_ms": dict(img=os.path.join(BASE, "books", "zixuji_ms", "img"),
                      rows="ocr_row_fb"),
}


def col_profile(seg):
    """横向投影 → 列心候选（峰）。"""
    prof = (seg < INK).sum(axis=0).astype(np.float32)
    if prof.max() <= 0:
        return []
    k = max(3, len(prof) // 30 | 1)
    sm = np.convolve(prof, np.ones(k) / k, mode="same")
    thr = sm.max() * 0.30
    peaks = []
    i = 1
    while i < len(sm) - 1:
        if sm[i] >= sm[i - 1] and sm[i] > sm[i + 1] and sm[i] > thr:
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


def cut_cells_v(strip, n_cells, pitch_hint=None):
    """纵向**投影**切字格：墨行区间（比等分准；等分在 det 段含错位时必错）。"""
    H = strip.shape[0]
    if H < 10:
        return []
    prof = (strip < INK).sum(axis=1)
    rs = []
    st = None
    for i, v in enumerate(prof):
        if v > 0 and st is None:
            st = i
        elif v == 0 and st is not None:
            rs.append((st, i))
            st = None
    if st is not None:
        rs.append((st, H))
    # 合并过近的区间（同一字被笔画断开）
    merged = []
    for a, b in rs:
        if merged and a - merged[-1][1] < 5:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    cells = [(a, b) for a, b in merged if b - a >= 10]
    if not cells:
        return []
    # 过长的段（>2.2 倍中位高）再均分
    hs = sorted(b - a for a, b in cells)
    med = hs[len(hs) // 2]
    out = []
    for a, b in cells:
        if b - a > med * 2.2:
            k = int(round((b - a) / float(med)))
            step = (b - a) / float(k)
            for j in range(k):
                out.append((int(a + j * step), int(a + (j + 1) * step)))
        else:
            out.append((a, b))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="jinyuan_ms")
    ap.add_argument("--pages", default="11,20,35,50,80")
    ap.add_argument("--width-mult", default="0.9,1.1,1.3,1.5",
                    help="窄带宽度 = 字距 × 该系数")
    ap.add_argument("--center-mode", default="peak,box",
                    help="peak=用横向投影列心；box=用框心")
    ap.add_argument("--out", default=os.path.join(BASE, "work", "e90_params.json"))
    ap.add_argument("--dump", default=os.path.join(BASE, "work", "e90_dump"))
    a = ap.parse_args()
    cfg = SPECS[a.spec]
    os.makedirs(a.dump, exist_ok=True)

    from rapidocr_onnxruntime import RapidOCR
    MDIR = os.path.join(BASE, "models")
    eng = RapidOCR(
        det_model_path=os.path.join(MDIR, "ch_PP-OCRv4_det_infer.onnx"),
        rec_model_path=os.path.join(MDIR, "ch_PP-OCRv4_rec_infer.onnx"),
    )
    rec = eng.text_recognizer
    rec.rec_batch_num = 8

    pages = [int(x) for x in a.pages.split(",") if x]
    mults = [float(x) for x in a.width_mult.split(",")]
    modes = a.center_mode.split(",")

    # 收集每页每 det 段的 (seg, 原文本)
    jobs = []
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
        for si, it in enumerate(its):
            x0, x1 = int(it["x0"]), int(it["x1"])
            y0, y1 = int(it["y0"]), int(it["y1"])
            seg = g[y0:y1, x0:x1]
            if seg.size == 0:
                continue
            orig = "".join(HAN.findall(it.get("text", "") or ""))
            if len(orig) < 4:
                continue
            jobs.append((pg, si, seg, orig))

    print("样本 det 段 %d（来自 %d 页）" % (len(jobs), len(pages)), flush=True)

    # ★ 字距估计：**页内多栏联合投票**（逐栏 ACF 的中位）——
    #   逐栏 ACF 在粘连段会跑到 2×/3× 倍频（实测段1 得 355 ≈ 2×177），
    #   故取页内中位并剔除离群值。
    import jie_grid as JG
    from collections import defaultdict
    by_page = defaultdict(list)
    for pg, si, seg, orig in jobs:
        W = seg.shape[1]
        w = int(W * 0.5); xs = (W - w) // 2
        q = JG.est_pitch_acf(JG._profile(seg[:, xs:xs + w]))
        if q:
            by_page[pg].append(q)
    pit_of_page = {}
    for pg, lst in by_page.items():
        lst2 = sorted(lst)
        med = lst2[len(lst2) // 2]
        # 剔除 >1.6×中位 的倍频离群值，再取中位
        good = [x for x in lst2 if x <= med * 1.6]
        pit_of_page[pg] = float(np.median(good)) if good else med
    pit = float(np.median(list(pit_of_page.values()))) if pit_of_page else 150.0
    print("字距估计（页内联合投票）全局中位 %.0f px" % pit, flush=True)
    # 同时记录「段高/识别字数」作为交叉校验
    alt = [seg.shape[0] / float(len(orig)) for pg, si, seg, orig in jobs
           if len(orig) >= 4]
    print("  交叉校验（段高/识别字数）中位 %.0f px" % (np.median(alt) if alt else 0),
          flush=True)

    res = {}
    for mode in modes:
        for mult in mults:
            key = "%s_%.1f" % (mode, mult)
            tot_orig = tot_new = 0
            lcs_sum = 0
            n_ok = 0
            t0 = time.time()
            for pg, si, seg, orig in jobs:
                n = len(orig)
                pp = pit_of_page.get(pg, pit)
                # 用 pitch 推算真实格数（识别字数可能漏识 ⇒ 不能直接等分）
                n_real = int(round(seg.shape[0] / max(1.0, pp)))
                if mode == "peak":
                    peaks = col_profile(seg)
                    if not peaks:
                        continue
                    peaks.sort(key=lambda p: -p[2])
                    cl, cr, _ = peaks[0]
                else:
                    cl, cr = 0, seg.shape[1]
                # 窄带：以列心为中心，宽 = 字距×mult
                ccen = (cl + cr) // 2
                half = int(pit * mult / 2.0)
                x0 = max(0, ccen - half); x1 = min(seg.shape[1], ccen + half)
                strip = seg[:, x0:x1]
                if strip.size == 0:
                    continue
                cells = cut_cells_v(strip, n_real, pp)
                if not cells:
                    continue
                crops = []
                ok = True
                for (ca, cb) in cells:
                    cc = strip[ca:cb, :]
                    if cc.size == 0 or (cc < INK).mean() < 0.02:
                        ok = False
                        break
                    crops.append(cv2.cvtColor(cc, cv2.COLOR_GRAY2BGR))
                if not crops or not ok:
                    continue
                try:
                    r = rec(crops)
                    if isinstance(r, tuple):
                        r = r[0]
                    txt = "".join((x[0] if x else "") for x in r)
                except Exception:
                    continue
                han = "".join(HAN.findall(txt))
                if not han:
                    continue
                sm = difflib.SequenceMatcher(None, orig, han, autojunk=False)
                lcs = sum(j2 - j1 for tg, i1, i2, j1, j2 in sm.get_opcodes()
                          if tg == "equal")
                lcs_sum += lcs
                tot_orig += len(orig)
                tot_new += len(han)
                n_ok += 1
                if len(han) > len(orig):
                    n_ok_grew = 1
            res[key] = dict(n_seg=n_ok, orig=tot_orig, new=tot_new,
                            lcs=lcs_sum, elapsed=round(time.time() - t0, 1))
            r = res[key]
            print("  %-12s 段%4d｜原%6d 新%6d（%+.1f%%）｜LCS/原 %.4f｜%.0fs"
                  % (key, r["n_seg"], r["orig"], r["new"],
                     100.0 * (r["new"] - r["orig"]) / max(1, r["orig"]),
                     r["lcs"] / max(1, r["orig"]), r["elapsed"]), flush=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("-> %s" % a.out)


if __name__ == "__main__":
    main()
