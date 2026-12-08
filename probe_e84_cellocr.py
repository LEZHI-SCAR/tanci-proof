# -*- coding: utf-8 -*-
"""E-84：栏级**字格切分 + 逐格识别**（不依赖 det 的完整性）。

E-83 实测：det 把一栏切成不连续的若干段（段间有 y 空隙 ⇒ 中间的字 det 漏检），
⇒ 无论怎么重排都补不回漏掉的字。
⇒ **放弃 det 的切分，只用它的「栏」定位**（栏 cx 可靠），
   在栏的**整个 y 跨度**上做**字格切分**（`jie_grid.split_cells`，E-61 修复版），
   再逐格识别 ⇒ 覆盖率不再受 det 漏检影响。

流程：
  1) 栏聚类（cx 间隙双峰，探针实测：栏内 ≤28px / 栏间 ≥118px）；
  2) 每栏取 (x0,x1) 的**并集**与 (y0,y1) 的**并集** ⇒ 栏的完整矩形；
  3) 裁栏条带 → `jie_grid.split_cells` 切字格（页内多栏联合投票定 pitch）；
  4) 逐字格识别 → 串成栏文本。

用法（副环境）：
  python probe_e84_cellocr.py --spec jinyuan_ms --pages 11,20,35 --limit-cols 8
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
import jie_grid as JG  # noqa: E402
from probe_e83_cellocr import cluster_columns  # noqa: E402

HAN = re.compile(r"[\u4e00-\u9fff]")
SPECS = {
    "jinyuan_ms": dict(img=os.path.join(BASE, "books", "jinyuan_ms", "img"),
                       rows="ocr_row"),
    "zixuji_ms": dict(img=os.path.join(BASE, "books", "zixuji_ms", "img"),
                      rows="ocr_row_fb"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="jinyuan_ms")
    ap.add_argument("--pages", default="11,20,35")
    ap.add_argument("--limit-cols", type=int, default=6)
    ap.add_argument("--dump-dir", default=os.path.join(BASE, "work", "e84_cells"))
    ap.add_argument("--out", default=os.path.join(BASE, "work", "e84_sample.json"))
    a = ap.parse_args()
    cfg = SPECS[a.spec]
    os.makedirs(a.dump_dir, exist_ok=True)

    # ★ 只用 **rec**（det 的栏框不可靠：它把一栏切成不连续段、中间漏检）
    #   构造 RapidOCR 实例（自动配好 config）后取其 text_recognizer
    #   ⇒ TextRecognizer 接受图像列表 ⇒ 批量识别，比逐张快一个量级
    from rapidocr_onnxruntime import RapidOCR
    MDIR = os.path.join(BASE, "models")
    _eng = RapidOCR(
        det_model_path=os.path.join(MDIR, "ch_PP-OCRv4_det_infer.onnx"),
        rec_model_path=os.path.join(MDIR, "ch_PP-OCRv4_rec_infer.onnx"),
    )
    rec = _eng.text_recognizer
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

        # 栏矩形（x/y 并集）
        boxes = []
        for c in cols:
            x0 = min(i["x0"] for i in c); x1 = max(i["x1"] for i in c)
            y0 = min(i["y0"] for i in c); y1 = max(i["y1"] for i in c)
            boxes.append((int(x0), int(x1), int(y0), int(y1)))
        # 页内多栏联合投票：逐栏估 ACF 基频，取中位数作 pitch_ref
        cands = []
        for (x0, x1, y0, y1) in boxes:
            strip = g[y0:y1, x0:x1]
            if strip.size == 0:
                continue
            W = strip.shape[1]
            w = int(W * 0.8); xs = (W - w) // 2
            p = JG.est_pitch_acf(JG._profile(strip[:, xs:xs + w]))
            if p and 0.30 * W <= p <= 1.20 * W:
                cands.append(p)
        pitch_ref = float(np.median(cands)) if len(cands) >= 3 else None
        print("   页内 pitch 候选 %s ⇒ ref=%s"
              % (["%.0f" % c for c in sorted(cands)],
                 ("%.1f" % pitch_ref) if pitch_ref else "None"), flush=True)

        pcols = []
        for ci, (x0, x1, y0, y1) in enumerate(boxes[:a.limit_cols]):
            strip = g[y0:y1, x0:x1]
            if strip.size == 0:
                continue
            cells = JG.split_cells(strip, pitch_ref=pitch_ref)
            if not cells:
                continue
            # 逐格裁图 + 识别
            crops, ys = [], []
            for (ca, cb) in cells:
                if cb - ca < 10:
                    continue
                cc = strip[ca:cb, :]
                if cc.size == 0 or (cc < 150).mean() < 0.02:
                    continue
                crops.append(cv2.cvtColor(cc, cv2.COLOR_GRAY2BGR))
                ys.append((ca, cb))
            if not crops:
                continue
            try:
                res = rec(crops)
                if isinstance(res, tuple):
                    res = res[0]          # ★ 返回 (rec_res, elapse)
                txt = "".join((r[0] if r else "") for r in res)
            except Exception as e:
                print("   ★ 识别异常：%r" % (e,), flush=True)
                txt = ""
            han = "".join(HAN.findall(txt))
            pcols.append(dict(col=ci, n_cells=len(crops), text=han,
                              box=(x0, x1, y0, y1),
                              pitch=float(pitch_ref) if pitch_ref else None))
            print("   栏%-2d 格%2d 字%2d 「%s」"
                  % (ci, len(crops), len(han), han[:28]), flush=True)
            # 存图供目视
            for k, (ca, cb) in enumerate(ys[:6]):
                Image.fromarray(strip[ca:cb, :]).save(os.path.join(
                    a.dump_dir, "p%04d_c%02d_g%02d.png" % (pg, ci, k)))
        out_pages.append(dict(page=pg, n_cols=len(boxes), cols=pcols))
    json.dump(out_pages, open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("-> %s（%.0fs）" % (a.out, time.time() - t_all))


if __name__ == "__main__":
    main()
