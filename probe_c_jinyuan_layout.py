# -*- coding: utf-8 -*-
"""路线 C 探针 v2：金魚緣 det 行框聚类定栏（+可选每栏拉直重识别）。

v1 教训：det 行框被歪斜撑宽（w 中位 187 ≈ 栏距 190），0.8*w 阈值把相邻栏并掉；
cx 间隙双峰：栏内 ≤28px / 栏间 ≥118px ⇒ 阈值取 max(0.5*w_med, 40)≈93px。
另外大画布 warp + 全画布重识别慢且差 ⇒ C2 改紧画布、只对 |lean|≥0.5° 的栏重识别。

变体：
  C1 定栏排序（零额外推理）：一次 det 的行框聚类成栏，栏右→左、栏内 cy 排序。
  C2 定栏+拉直重识别：每栏裁紧画布，按栏行框长轴中位角 warp 拉直后重跑 det+rec。

对比基线 v0：books/jinyuan_ms/ocr_row/pNNNN.json。
指标：汉字数 / 平均置信度 / 恰 7 字段占比 / 可读性样本（输出 md）。
用法（副环境）：
    ".../python.exe" probe_c_jinyuan_layout.py --pages 100,150,200,300,400
"""
import argparse
import json
import os
import re
import time

import cv2
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(BASE, "books", "jinyuan_ms", "img")
OUT = os.path.join(BASE, "books", "jinyuan_ms", "c_probe")
MDIR = os.path.join(BASE, "models")
HAN = re.compile(r"[\u3400-\u9fff]")
_eng = None


def get_engine():
    global _eng
    if _eng is None:
        from rapidocr_onnxruntime import RapidOCR
        _eng = RapidOCR(
            det_model_path=os.path.join(MDIR, "ch_PP-OCRv4_det_infer.onnx"),
            rec_model_path=os.path.join(MDIR, "ch_PP-OCRv4_rec_infer.onnx"),
        )
    return _eng


def box_lean(quad):
    """行框长轴相对竖直方向的偏角（度，右倾为正）；横框返回 None。"""
    pts = quad.reshape(-1, 2)
    best, blen = None, -1.0
    for i in range(4):
        v = pts[(i + 1) % 4] - pts[i]
        l = float(np.hypot(v[0], v[1]))
        if l > blen:
            blen, best = l, v
    if abs(best[1]) < abs(best[0]):
        return None
    v = best if best[1] > 0 else -best
    return float(np.degrees(np.arctan2(v[0], v[1])))


def parse_boxes(r):
    items = []
    if r:
        for box, txt, sc in r:
            q = np.array(box, dtype=np.float64)
            x0, x1 = q[:, 0].min(), q[:, 0].max()
            y0, y1 = q[:, 1].min(), q[:, 1].max()
            items.append(dict(text=txt, score=float(sc),
                              cx=float((x0 + x1) / 2), cy=float((y0 + y1) / 2),
                              w=float(x1 - x0), h=float(y1 - y0),
                              x0=float(x0), x1=float(x1),
                              y0=float(y0), y1=float(y1),
                              lean=box_lean(q)))
    return items


def cluster_columns(items):
    vs = [d for d in items if d["lean"] is not None]
    hs = [d for d in items if d["lean"] is None]
    if not vs:
        return [], hs
    w_med = float(np.median([d["w"] for d in vs]))
    thr = max(0.5 * w_med, 40.0)
    vs.sort(key=lambda d: d["cx"])
    cols, cur = [], [vs[0]]
    for d in vs[1:]:
        if d["cx"] - cur[-1]["cx"] > thr:
            cols.append(cur)
            cur = [d]
        else:
            cur.append(d)
    cols.append(cur)
    return cols, hs


def col_output(col):
    segs = sorted(col, key=lambda d: d["cy"])
    return dict(lean=round(float(np.median([d["lean"] for d in segs])), 2),
                col_cx=round(float(np.mean([d["cx"] for d in segs])), 1),
                score=round(float(np.mean([d["score"] for d in segs])), 4),
                text="".join(s["text"] for s in segs))


def straighten_rec(col, rgb):
    """栏裁紧画布 → 按中位 lean 拉直 → 重跑 det+rec，段按 cy 排序。"""
    lean = float(np.median([d["lean"] for d in col]))
    H, W = rgb.shape[:2]
    x0 = max(0, int(min(d["x0"] for d in col)) - 10)
    x1 = min(W, int(max(d["x1"] for d in col)) + 10)
    y0 = max(0, int(min(d["y0"] for d in col)) - 10)
    y1 = min(H, int(max(d["y1"] for d in col)) + 10)
    crop = rgb[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    a = np.radians(abs(lean))
    mx = int(np.sin(a) * ch) + 8
    my = int(np.sin(a) * cw) + 8
    M = cv2.getRotationMatrix2D((cw / 2, ch / 2), -lean, 1.0)
    M[0, 2] += mx
    M[1, 2] += my
    canvas = cv2.warpAffine(crop, M, (cw + 2 * mx, ch + 2 * my),
                            flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    rr, _ = get_engine()(canvas)
    out = parse_boxes(rr)
    segs = sorted(out, key=lambda d: d["cy"])
    return dict(lean=round(lean, 2), col_cx=round(float(np.mean([d["cx"] for d in col])), 1),
                score=round(float(np.mean([d["score"] for d in segs])), 4) if segs else 0.0,
                text="".join(s["text"] for s in segs))


def run_page(g1):
    png = os.path.join(IMG, "p%05d.png" % g1)
    rgb = cv2.cvtColor(cv2.imread(png), cv2.COLOR_BGR2RGB)
    r, _ = get_engine()(rgb)
    items = parse_boxes(r)
    cols, hs = cluster_columns(items)
    c1_cols = sorted([col_output(c) for c in cols], key=lambda d: -d["col_cx"])
    c2_cols, skipped = [], 0
    for c in cols:
        lean = float(np.median([d["lean"] for d in c])) if c else 0.0
        if lean is not None and abs(lean) >= 0.5:
            c2_cols.append(straighten_rec(c, rgb))
        else:
            c2_cols.append(col_output(c))
            skipped += 1
    c2_cols.sort(key=lambda d: -d["col_cx"])
    hz = [dict(text=h["text"], score=round(h["score"], 4)) for h in
          sorted(hs, key=lambda d: -d["cx"])]
    return dict(page=g1, c1=dict(columns=c1_cols, horiz=hz),
                c2=dict(columns=c2_cols, horiz=hz, n_straight=len(cols) - skipped),
                n_cols=len(cols))


def stats_of(columns, horiz):
    texts = [c["text"] for c in columns] + [h["text"] for h in horiz]
    sc = [c["score"] for c in columns] + [h["score"] for h in horiz]
    return dict(hanzi=sum(len(HAN.findall(t)) for t in texts),
                items=len(texts),
                mean_score=round(float(np.mean(sc)), 4) if sc else 0.0,
                seven=sum(1 for t in texts if len(HAN.findall(t)) == 7))


def v0_stats(g1):
    p = os.path.join(BASE, "books", "jinyuan_ms", "ocr_row", "p%04d.json" % g1)
    d = json.load(open(p, encoding="utf-8"))
    return stats_of([dict(text=i["text"], score=i["score"]) for i in d["items"]], [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", default="100,150,200,300,400")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for g1 in [int(x) for x in a.pages.split(",")]:
        t0 = time.time()
        res = run_page(g1)
        el = time.time() - t0
        with open(os.path.join(OUT, "p%04d.json" % g1), "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        s0 = v0_stats(g1)
        s1 = stats_of(res["c1"]["columns"], res["c1"]["horiz"])
        s2 = stats_of(res["c2"]["columns"], res["c2"]["horiz"])
        rows.append((g1, s0, s1, s2))
        print("p%04d v0[h%d i%d s%.4f 7:%d] C1[h%d i%d s%.4f 7:%d] C2[h%d i%d s%.4f 7:%d] cols=%d straight=%d %.0fs"
              % (g1, s0["hanzi"], s0["items"], s0["mean_score"], s0["seven"],
                 s1["hanzi"], s1["items"], s1["mean_score"], s1["seven"],
                 s2["hanzi"], s2["items"], s2["mean_score"], s2["seven"],
                 res["n_cols"], res["c2"]["n_straight"], el), flush=True)
    for k in ("hanzi", "items", "seven"):
        print("TOTAL %s: v0=%d C1=%d C2=%d" % (k, sum(r[1][k] for r in rows),
              sum(r[2][k] for r in rows), sum(r[3][k] for r in rows)), flush=True)
    print("TOTAL mean_score: v0=%.4f C1=%.4f C2=%.4f" % (
        float(np.mean([r[1]["mean_score"] for r in rows])),
        float(np.mean([r[2]["mean_score"] for r in rows])),
        float(np.mean([r[3]["mean_score"] for r in rows]))), flush=True)


if __name__ == "__main__":
    main()
