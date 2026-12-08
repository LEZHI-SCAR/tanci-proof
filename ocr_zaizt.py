# -*- coding: utf-8 -*-
"""《再造天》石印本 OCR —— 单页验证版。

版式（实测）：
  * 一张 PDF 图 = 一个**对开页**（左右两个半叶），中缝为版心
  * 正文栏等距，pitch ≈ 64~66px（400dpi）
  * 版心含书名、目录标记、页码
  * 底纹/污渍需先做局部背景归一

流程：
  render -> binarize -> find_frame -> find_center_gutter
        -> 每半叶 valley_pitch 求 pitch -> 等距网格对齐切栏
        -> 每栏 FFT 定字格 pitch -> 切字 -> OCR
"""
import os, sys, json, time, argparse
import numpy as np
import cv2
import fitz
from PIL import Image

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
import page_layout as PL
import vcol as VC

MDIR = os.path.join(BASE, "models")
_rec = None


def get_rec():
    global _rec
    if _rec is None:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _rec = ort.InferenceSession(
            os.path.join(MDIR, "ch_PP-OCRv4_rec_infer.onnx"),
            sess_options=so, providers=["CPUExecutionProvider"])
    return _rec


def batch_recognize(images, batch_size=12):
    """批量识别 -> [(text, score)]"""
    if not images:
        return []
    rec = get_rec()
    meta = rec.get_modelmeta()
    raw = dict(meta.custom_metadata_map).get("character")
    char_list = ["blank"] + raw.splitlines() + [" "]
    results = [("", 0.0)] * len(images)
    ratios = [im.shape[1] / float(im.shape[0]) for im in images]
    order = np.argsort(np.array(ratios))
    H = 48
    for i in range(0, len(order), batch_size):
        sel = order[i:i + batch_size]
        max_ratio = max(ratios[j] for j in sel)
        img_width = int(H * max_ratio)
        batch = np.zeros((len(sel), 3, H, img_width), dtype=np.float32)
        for k, j in enumerate(sel):
            im = images[j]
            h, w = im.shape[:2]
            ratio = w / float(h)
            rw = img_width if np.ceil(H * ratio) > img_width else int(np.ceil(H * ratio))
            r = cv2.resize(im, (rw, H)).astype("float32")
            r = r.transpose((2, 0, 1)) / 255.0
            batch[k, :, :, :rw] = (r - 0.5) / 0.5
        outs = rec.run(None, {rec.get_inputs()[0].name: batch})[0]
        for k, j in enumerate(sel):
            res = outs[k]
            idx = res.argmax(axis=1)
            conf = res.max(axis=1)
            keep = [i for i in range(len(idx))
                    if idx[i] > 0 and idx[i] < len(char_list)]
            if not keep:
                results[j] = ("", 0.0)
            else:
                txt = "".join(char_list[idx[i]] for i in keep)
                results[j] = (txt, float(conf[keep].mean()))
    return results


def to_line_image(crops, pad=6):
    """把若干字格横向拼成一行（供横排识别器识别）。"""
    if not crops:
        return None
    hs = [c.shape[0] for c in crops]
    H = max(hs)
    W = sum(c.shape[1] for c in crops) + pad * (len(crops) - 1)
    canvas = np.full((H, W), 255, dtype=np.uint8)
    x = 0
    for c in crops:
        h, w = c.shape[:2]
        y = (H - h) // 2
        canvas[y:y + h, x:x + w] = c
        x += w + pad
    return canvas


# --------------------------------------------------------------- 字格切分

def est_pitch_fft(prof):
    """刻本/石印本每栏字严格等距，频谱在 1/pitch 处有主峰。"""
    x = prof.astype(float)
    x = x - x.mean()
    n = len(x)
    if n < 64:
        return 0
    N = 4 * n
    F = np.abs(np.fft.rfft(x, N))
    ks = np.arange(len(F))
    lo_f, hi_f = 1.0 / 400.0, 1.0 / 40.0
    band = (ks >= N * lo_f) & (ks <= N * hi_f)
    if not band.any():
        return 0
    k = int(np.argmax(F * band))
    return N / float(k) if k else 0


def split_cells(strip, refine=True):
    """竖排栏 -> 字格 [(y0,y1), ...]。"""
    H = strip.shape[0]
    prof = (strip < 200).sum(axis=1).astype(float)
    p0 = est_pitch_fft(prof)
    if p0 < 20:
        return []
    N0 = int(round(H / p0))
    if N0 < 2:
        return []
    best = None
    for N in range(max(2, N0 - 2), N0 + 3):
        pitch = H / float(N)
        if pitch < 20 or pitch > 600:
            continue
        for phase in range(0, int(pitch), 2):
            cuts = [int(phase + i * pitch) for i in range(N + 1)]
            cuts[0] = 0
            cuts[-1] = H
            sc = 0
            for a, b in zip(cuts[:-1], cuts[1:]):
                seg = prof[a:b]
                if len(seg) == 0:
                    continue
                sc += float(seg.min())       # 切点墨量越低越好
            if best is None or sc < best[0]:
                best = (sc, N, pitch, phase)
    if best is None:
        return []
    _, N, pitch, phase = best
    cuts = [int(phase + i * pitch) for i in range(N + 1)]
    cuts[0] = 0
    cuts[-1] = H
    if refine:
        cuts = refine_cuts(prof, cuts, pitch)
    cells = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a >= 25:
            cells.append((a, b))
    return cells


def refine_cuts(prof, cuts, pitch, win=0.22):
    """把每条切线移到附近墨量最低处。"""
    out = [cuts[0]]
    for c in cuts[1:-1]:
        lo = max(out[-1] + 1, int(c - pitch * win))
        hi = min(int(c + pitch * win), len(prof) - 1)
        if hi <= lo:
            out.append(c)
            continue
        seg = prof[lo:hi]
        out.append(lo + int(np.argmin(seg)))
    out.append(cuts[-1])
    return out


def crop_glyph(cell):
    hp = (cell < 200).sum(axis=0)
    nz = np.where(hp > 0)[0]
    if len(nz) == 0:
        return None
    return cell[:, nz[0]:nz[-1] + 1]


# --------------------------------------------------------------- 页处理

def recognize_column(strip, per_line=5):
    cells = split_cells(strip)
    glyphs = []
    for a, b in cells:
        c = crop_glyph(strip[a:b, :])
        if c is None or c.shape[0] < 10 or c.shape[1] < 5:
            continue
        glyphs.append(c)
    if not glyphs:
        return "", 0, 0.0
    imgs = []
    for i in range(0, len(glyphs), per_line):
        im = to_line_image(glyphs[i:i + per_line])
        if im is None:
            continue
        im = cv2.copyMakeBorder(im, 10, 10, 14, 14, cv2.BORDER_CONSTANT, value=255)
        imgs.append(cv2.cvtColor(im, cv2.COLOR_GRAY2BGR))
    res = batch_recognize(imgs)
    txt = "".join(t for t, _ in res)
    scs = [s for _, s in res if s > 0]
    return txt, len(glyphs), (sum(scs) / len(scs) if scs else 0.0)


def render_page(d, pno, dpi=400):
    pix = d[pno].get_pixmap(dpi=dpi)
    a = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if a.ndim == 3:
        return a[:, :, 0]
    return a


def process_page(g, debug=False):
    m = PL.binarize(g)
    fr = PL.find_frame(m)
    top, bottom, left, right = fr
    gut = PL.find_center_gutter(m, fr, gray=g)
    gx = gut[0] if gut else None
    halves = ([(left, gx - 3), (gx + 3, right)] if gx else [(left, right)])
    cols = []
    for hi, (hx0, hx1) in enumerate(halves):
        band = m[top:bottom + 1, hx0:hx1 + 1]
        if band.size == 0:
            continue
        prof = band.sum(axis=0).astype(float)
        pitch, sup = VC.valley_pitch(prof)
        if pitch < 20:
            continue
        N = int(round((hx1 - hx0) / pitch))
        if N < 2:
            continue
        cs = VC.split_columns(m, hx0, hx1, top, bottom, N=N)
        for a, b in cs:
            cols.append((a, b, hi))
    items = []
    for x0, x1, hi in cols:
        strip = g[top:bottom + 1, x0:x1 + 1]
        s = strip[20:-16, :] if strip.shape[0] > 60 else strip
        if s.size == 0 or (s < 200).sum() < 150:
            continue
        txt, nch, sc = recognize_column(s)
        if not txt:
            continue
        items.append(dict(text=txt, score=sc, chars=nch, half=hi,
                          ox=float((x0 + x1) / 2)))
    return items, fr, gx, len(cols)


if __name__ == "__main__":
    PDF = r"D:\文稿夹\新书\再造天\版本二·NLC锦章书局石印本（绘图本）\01_再造天_第一冊.pdf"
    d = fitz.open(PDF)
    for pno in [int(x) for x in sys.argv[1:]] or [9, 14, 18, 22]:
        t0 = time.time()
        g = render_page(d, pno)
        items, fr, gx, ncol = process_page(g)
        print("== p%d %.1fs frame=%s gutter=%s cols=%d items=%d"
              % (pno, time.time() - t0, fr, gx, ncol, len(items)))
        for it in items:
            print("   h%d x=%-7.0f n=%-3d sc=%.2f %s"
                  % (it["half"], it["ox"], it["chars"], it["score"], it["text"]))
