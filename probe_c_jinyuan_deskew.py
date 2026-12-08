# -*- coding: utf-8 -*-
"""C 路线探针：金魚緣 RapidOCR det 行框聚类定栏 + 每栏 Hough/minAreaRect 歪斜拉直。

v0 失败模式（实测）：部分页 det 框为跨栏横段（w>h），rec 吃多栏横条出乱码；
本探针对每页：det 框 x 投影聚类定栏 → 逐栏裁切 → 估歪斜角 → 拉直 →
竖列转横条（自适应方向）→ rec。与行级 v0 对比汉字吞吐/置信度/文本可读性。

副环境运行：  ".../python.exe" probe_c_jinyuan_deskew.py --pages 100,180,200,300,450
产物：work/c_probe_jinyuan_deskew.json + work/c_probe_jinyuan_samples/pNNNN.cmp.txt
"""
import argparse
import json
import os

import cv2
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(BASE, "books", "jinyuan_ms", "img")
OCR_ROW = os.path.join(BASE, "books", "jinyuan_ms", "ocr_row")
OUT_DIR = os.path.join(BASE, "work", "c_probe_jinyuan_samples")
MDIR = os.path.join(BASE, "models")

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


def rec_only(im):
    """对单条水平文本图做 rec；返回 (text, score)。先试 rec-only 开关，失败退回全管线。"""
    eng = get_engine()
    try:
        r, _ = eng(im, use_det=False, use_cls=False, use_rec=True)
        if r:
            return r[0][0], float(r[0][1])
        return "", 0.0
    except Exception:
        r, _ = eng(im)
        if r:
            best = max(r, key=lambda x: x[2])
            return best[1], float(best[2])
        return "", 0.0


def cluster_columns(boxes, W):
    """det 框 x 覆盖投影 → 栏带。返回 [(x0,x1)]，右→左。"""
    cov = np.zeros(W, dtype=np.float32)
    for x0, x1, y0, y1 in boxes:
        cov[int(max(0, x0)):int(min(W, x1))] += 1.0
    # 平滑后取覆盖带
    k = 15
    ker = np.ones(k) / k
    sm = np.convolve(cov, ker, mode="same")
    thr = max(0.15, sm.max() * 0.12)
    mask = sm > thr
    bands = []
    i = 0
    while i < W:
        if mask[i]:
            j = i
            while j < W and mask[j]:
                j += 1
            if j - i > 30:  # 栏最小宽
                bands.append((i, j))
            i = j
        else:
            i += 1
    bands.sort(key=lambda b: -b[0])  # 右→左
    return bands


def est_skew(crop):
    """对栏图（竖排）估歪斜角：ink 像素 minAreaRect。返回偏离竖直的角度 deg（右倾为正）。"""
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY_INV, 31, 15)
    ys, xs = np.nonzero(bw)
    if len(xs) < 500:
        return 0.0
    sub = np.random.default_rng(0).choice(len(xs), size=min(len(xs), 30000),
                                          replace=False)
    pts = np.stack([xs[sub], ys[sub]], axis=1).astype(np.float32)
    (_cx, _cy), (w, h), ang = cv2.minAreaRect(pts)
    # minAreaRect 角度归一到相对竖直的偏角
    if w > h:
        ang = ang + 90.0
    a = ang if ang <= 45 else ang - 90.0  # ang 定义：边与 x 轴夹角
    # OpenCV minAreaRect 角度语义随版本：统一取绝对偏角、符号按四点法复核
    if abs(a) > 20:
        a = 0.0
    return a


def deskew(crop, ang):
    if abs(ang) < 0.3:
        return crop
    h, w = crop.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    return cv2.warpAffine(crop, M, (w, h), flags=cv2.INTER_CUBIC,
                          borderValue=(255, 255, 255))


def split_column_cells(crop):
    """竖排栏图 → 逐字横条（自适应用 rec 方向）。返回 [(text,score,flip)] 拼接前的字条。

    竖排列裁出后逐段（按 y 等分 ~5 字一段）旋转 90° 送 rec；
    方向（顺/逆时针）按小样得分自适应用于全页。
    """
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY_INV, 31, 15)
    rows = bw.sum(axis=1)  # 每行 ink 量
    H = crop.shape[0]
    # 找字间空隙切分段
    segs = []
    i = 0
    thr = rows.max() * 0.05 if rows.max() > 0 else 0
    while i < H:
        if rows[i] > thr:
            j = i
            while j < H and (rows[j] > thr or (j + 12 < H and rows[j:j + 12].max() > thr)):
                j += 1
            if j - i > 12:
                segs.append((i, j))
            i = j
        else:
            i += 1
    return segs


def rec_column(crop, rot_ccw):
    """竖排栏 → 转横 rec。rot_ccw=False 顺时针。返回 (text, mean_score)。"""
    H = crop.shape[0]
    segs = split_column_cells(crop)
    # 段过大（>350px）再等分，防多字粘连超出 rec 能力
    pieces = []
    for y0, y1 in segs:
        n = max(1, int(np.ceil((y1 - y0) / 300.0)))
        step = (y1 - y0) / n
        for k in range(n):
            pieces.append((int(y0 + k * step), int(y0 + (k + 1) * step)))
    texts, scores = [], []
    for y0, y1 in pieces:
        strip = crop[max(0, y0 - 4):min(H, y1 + 4)]
        if strip.shape[0] < 10 or strip.shape[1] < 10:
            continue
        s = np.rot90(strip, 1 if rot_ccw else 2).copy()  # 1=CCW 2=CW(经两次90)
        if not rot_ccw:
            s = np.rot90(strip, -1).copy()
        t, sc = rec_only(s)
        if t:
            texts.append(t)
            scores.append(sc)
    return "".join(texts), (float(np.mean(scores)) if scores else 0.0)


def process_page(g1):
    png = os.path.join(IMG, "p%05d.png" % g1)
    from PIL import Image
    im = np.array(Image.open(png).convert("RGB"))
    H, W = im.shape[:2]
    eng = get_engine()
    r, _ = eng(im)
    boxes = []
    if r:
        for box, _txt, _sc in r:
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            boxes.append((min(xs), max(xs), min(ys), max(ys)))
    bands = cluster_columns(boxes, W)
    # 自适应方向：取最宽栏小样试两个方向
    rot_ccw = True
    if bands:
        bx0, bx1 = bands[0]
        probe = im[:, max(0, bx0 - 6):min(W, bx1 + 6)]
        if probe.size:
            t1, s1 = rec_column(probe, True)
            t2, s2 = rec_column(probe, False)
            rot_ccw = s1 >= s2
    cols = []
    for bx0, bx1 in bands:
        crop = im[:, max(0, bx0 - 6):min(W, bx1 + 6)]
        if crop.shape[1] < 20:
            continue
        ang = est_skew(crop)
        crop2 = deskew(crop, -ang if ang else 0)  # 拉直
        txt, sc = rec_column(crop2, rot_ccw)
        cols.append(dict(x0=bx0, x1=bx1, skew=round(ang, 2),
                         text=txt, score=round(sc, 4),
                         hanzi=sum(1 for c in txt if "\u4e00" <= c <= "\u9fff")))
    return dict(page=g1, rot_ccw=rot_ccw, n_cols=len(cols), cols=cols,
                img_w=W, img_h=H)


def v0_stats(g1):
    p = os.path.join(OCR_ROW, "p%04d.json" % g1)
    d = json.load(open(p, encoding="utf-8"))
    txt = "".join(it["text"] for it in d["items"])
    hz = sum(1 for c in txt if "\u4e00" <= c <= "\u9fff")
    sc = [it["score"] for it in d["items"]]
    return dict(hanzi=hz, mean_score=round(float(np.mean(sc)) if sc else 0, 4),
                n_items=len(d["items"]), text=txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", default="100,180,200,300,450")
    a = ap.parse_args()
    pages = [int(x) for x in a.pages.split(",")]
    os.makedirs(OUT_DIR, exist_ok=True)
    report = []
    for g1 in pages:
        v1 = process_page(g1)
        v0 = v0_stats(g1)
        v1_hz = sum(c["hanzi"] for c in v1["cols"])
        v1_sc = [c["score"] for c in v1["cols"] if c["hanzi"] > 0]
        cmp = dict(page=g1,
                   v0=dict(hanzi=v0["hanzi"], mean_score=v0["mean_score"],
                           n_items=v0["n_items"]),
                   v1=dict(hanzi=v1_hz, mean_score=round(float(np.mean(v1_sc)), 4)
                           if v1_sc else 0.0, n_cols=v1["n_cols"]),
                   skew_angles=[c["skew"] for c in v1["cols"]])
        report.append(cmp)
        # side-by-side 人工判读文件
        out = ["# p%04d  v0(行级) vs v1(定栏+拉直)" % g1, "",
               "== v0 汉字 %d / 均分 %.3f / %d 框 ==" % (v0["hanzi"],
                                                        v0["mean_score"], v0["n_items"]),
               v0["text"][:1200], "",
               "== v1 汉字 %d / 均分 %.3f / %d 栏 ==" % (v1_hz,
                                                        cmp["v1"]["mean_score"],
                                                        v1["n_cols"]), ""]
        for c in v1["cols"]:
            out.append("[栏 x=%d-%d 斜%.1f° 分%.2f] %s" % (c["x0"], c["x1"],
                                                           c["skew"], c["score"],
                                                           c["text"][:200]))
        with open(os.path.join(OUT_DIR, "p%04d.cmp.txt" % g1), "w",
                  encoding="utf-8") as f:
            f.write("\n".join(out))
        print("p%04d  v0: %3d字 %.3f | v1: %3d字 %.3f %d栏" %
              (g1, v0["hanzi"], v0["mean_score"], v1_hz,
               cmp["v1"]["mean_score"], v1["n_cols"]), flush=True)
    with open(os.path.join(BASE, "work", "c_probe_jinyuan_deskew.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("DONE -> work/c_probe_jinyuan_deskew.json")


if __name__ == "__main__":
    main()
