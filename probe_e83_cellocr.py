# -*- coding: utf-8 -*-
"""E-83：《金魚緣》《子虛記》**栏聚类 → 字格切分 → 逐格识别**重跑探针。

问题（E-82 实测）：
  行级 OCR 把**一整列**当一个文本行送进 rec ⇒ 模型输入宽度受限（320px）
  ⇒ 一列只认出 5~20 字（覆盖率仅 36.5%，每页 292 字 vs 应约 800 字）。

方案（复用《榴花梦》E-61 的成熟件）：
  1) **栏聚类**：cx 间隙双峰（探针实测：栏内 ≤28px / 栏间 ≥118px）
     ⇒ 阈值取 max(0.5*w_med, 40)；
  2) **栏内按 cy 排序**（阅读序：右起竖列、上→下）；
  3) **字格切分**：`jie_grid.split_cells`（E-61 三件套修复：自相关基频 +
     字高硬约束 + 页内多栏联合投票）⇒ 得到每个字的 (y0,y1)；
  4) **逐字格识别**（单字图，宽度自适应）⇒ 覆盖完整列。

用法（副环境）：
  python probe_e83_cellocr.py --spec jinyuan_ms --pages 11,20,35 --out work/e83_sample.json
"""
import argparse
import glob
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

HAN = re.compile(r"[\u4e00-\u9fff]")
SPECS = {
    "jinyuan_ms": dict(img=os.path.join(BASE, "books", "jinyuan_ms", "img"),
                       rows="ocr_row"),
    "zixuji_ms": dict(img=os.path.join(BASE, "books", "zixuji_ms", "img"),
                      rows="ocr_row_fb"),
}


def load_items(spec, page):
    base = os.path.join(BASE, "books", spec, SPECS[spec]["rows"])
    fn = os.path.join(base, "p%04d.json" % page)
    if not os.path.exists(fn):
        return None
    return json.load(open(fn, encoding="utf-8")).get("items", [])


def cluster_columns(items, w_med=None, gap_mult=0.5, gap_min=40):
    """按 cx 间隙双峰聚类成栏；返回 [(cx, [段...])]，栏序右→左。"""
    segs = sorted(items, key=lambda i: -i["cx"])
    if not segs:
        return []
    if w_med is None:
        w_med = float(np.median([i["x1"] - i["x0"] for i in segs]))
    thr = max(gap_mult * w_med, gap_min)
    cols = []
    cur = [segs[0]]
    for s in segs[1:]:
        if abs(cur[-1]["cx"] - s["cx"]) <= thr:
            cur.append(s)
        else:
            cols.append(cur)
            cur = [s]
    cols.append(cur)
    return cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="jinyuan_ms")
    ap.add_argument("--pages", default="11,20,35,50")
    ap.add_argument("--out", default=os.path.join(BASE, "work", "e83_sample.json"))
    a = ap.parse_args()
    cfg = SPECS[a.spec]
    pages = [int(x) for x in a.pages.split(",") if x]

    import torch
    from transformers import AutoTokenizer
    import punct_decide
    from train_punct_bert import BertPunct, BERT_DIR
    from rapidocr_onnxruntime import RapidOCR

    pages_out = []
    t_all = time.time()
    for pg in pages:
        its = load_items(a.spec, pg)
        if not its:
            print("p%d 无行级数据" % pg)
            continue
        png = os.path.join(cfg["img"], "p%05d.png" % pg)
        if not os.path.exists(png):
            png = os.path.join(cfg["img"], "p%04d.png" % pg)
        if not os.path.exists(png):
            print("p%d 无图" % pg)
            continue
        g = np.array(Image.open(png).convert("L"))
        t0 = time.time()
        cols = cluster_columns(its)
        # 栏内按 cy 升序
        cols = [sorted(c, key=lambda i: i["cy"]) for c in cols]
        print("p%d：%d 段 → %d 栏（%.1fs）" % (pg, len(its), len(cols),
                                                time.time() - t0), flush=True)
        # 输出每栏的段几何，供后续字格切分
        pages_out.append(dict(page=pg, W=int(g.shape[1]), H=int(g.shape[0]),
                              n_items=len(its), n_cols=len(cols),
                              cols=[[dict(cx=i["cx"], cy=i["cy"], x0=i["x0"],
                                           x1=i["x1"], y0=i["y0"], y1=i["y1"],
                                           n=len(HAN.findall(i.get("text", ""))),
                                           text="".join(HAN.findall(i.get("text", ""))))
                                      for i in c] for c in cols]))
    json.dump(pages_out, open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("-> %s（%.0fs）" % (a.out, time.time() - t_all))


if __name__ == "__main__":
    main()
