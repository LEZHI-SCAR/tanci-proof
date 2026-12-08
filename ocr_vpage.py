# -*- coding: utf-8 -*-
"""通用竖排古籍页 OCR 流水线（PDF 图像页 / DJVU 渲染页）。

核心算法（经《再造天》石印本实测验证）：

  1. **底纹抑制**  51x51 盒式滤波求背景，`bg - g > 阈值` 取墨迹，
     压掉纸底色、霉斑、水渍。
  2. **版框定位**  上下横贯线 + 左右竖线（贯穿率 >60%）。
  3. **栏距估计**  列投影深谷的**间距众数**（±15% 聚类）。
     实测《再造天》正文栏距 64~66px，稳定。
     —— 比 FFT / 自相关稳健：它们对非严格周期的投影不敏感，
        而众数法直接利用了"等距"这个硬约束。
  4. **等距切栏**  以栏距铺网格，每条界在 ±30% pitch 内对齐到最近的深谷。
     对开页的版心会自然形成一个"空栏"（无墨），后续按墨量剔除。
  5. **切字**      栏内 FFT 定字距 -> 等距网格 -> 逐格墨量最低点修正。
  6. **识别**      字格横向拼接成行 -> ch_PP-OCRv4 繁/简识别模型。

作者：WorkBuddy
"""
import os, sys, time, argparse, json
import numpy as np
import cv2

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
if BASE not in sys.path:
    sys.path.insert(0, BASE)
import page_layout as PL
import vcol as VC

MDIR = os.path.join(BASE, "models")
_rec = None
# 影印古籍是**繁体**，必须用繁体识别模型
# （简体模型会把「龍鳳國學」误识成「龙凤国学」，损失原貌）
REC_MODEL = "chinese_cht_PP-OCRv3_rec_infer.onnx"


def set_rec_model(name):
    global REC_MODEL
    REC_MODEL = name


def get_rec():
    global _rec
    if _rec is None:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _rec = ort.InferenceSession(
            os.path.join(MDIR, REC_MODEL),
            sess_options=so, providers=["CPUExecutionProvider"])
    return _rec


# --------------------------------------------------------------- 识别

def batch_recognize(images, batch_size=12):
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


def to_line_image(crops, pad=6, square=True):
    """把若干字格横向拼成一行（供横排识别器识别）。

    square=True 时每个字先归一化成**正方形**（保持纵横比 + 白边）。
    识别器按正方形汉字训练；若直接把高瘦的字（原画竖排，
    字高 > 字宽）横向拉齐，会被拉伸变形导致误识。
    """
    if not crops:
        return None
    norm = []
    for c in crops:
        if not square:
            norm.append(c)
            continue
        h, w = c.shape[:2]
        side = max(h, w)
        can = np.full((side, side), 255, dtype=np.uint8)
        y = (side - h) // 2
        x = (side - w) // 2
        can[y:y + h, x:x + w] = c
        norm.append(can)
    hs = [c.shape[0] for c in norm]
    H = max(hs)
    W = sum(c.shape[1] for c in norm) + pad * (len(norm) - 1)
    canvas = np.full((H, W), 255, dtype=np.uint8)
    x = 0
    for c in norm:
        h, w = c.shape[:2]
        y = (H - h) // 2
        canvas[y:y + h, x:x + w] = c
        x += w + pad
    return canvas


# --------------------------------------------------------------- 切字

def est_pitch_fft(prof, pmin=20, pmax=400):
    """列/行投影的 FFT 主峰 -> 周期（字距）。

    上下限放宽：原生扫描件字高可能只有 30~40px。
    """
    x = prof.astype(float)
    x = x - x.mean()
    n = len(x)
    if n < 64:
        return 0
    N = 4 * n
    F = np.abs(np.fft.rfft(x, N))
    ks = np.arange(len(F))
    band = (ks >= N / pmax) & (ks <= N / pmin)
    if not band.any():
        return 0
    k = int(np.argmax(F * band))
    return N / float(k) if k else 0


def refine_cuts(prof, cuts, pitch, win=0.22):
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


def split_cells(strip, ink=200, refine=True):
    """竖排栏 -> 字格 [(y0,y1), ...]。

    用**自适应墨迹**（Otsu 阈值）而不是固定灰度阈值 ——
    泛黄纸底上固定阈值会把底色当墨，FFT 找不到字距主峰。
    """
    H = strip.shape[0]
    gray = strip
    thr = ink
    if gray.min() < 200:
        # Otsu
        hist = np.bincount(gray.ravel(), minlength=256).astype(float)
        total = hist.sum()
        if total > 0:
            omega = np.cumsum(hist) / total
            mu = np.cumsum(hist * np.arange(256)) / total
            mu_t = mu[-1]
            denom = omega * (1 - omega)
            with np.errstate(divide="ignore", invalid="ignore"):
                sigma_b = np.where(denom > 0, (mu_t * omega - mu) ** 2 / denom, 0)
            k = int(np.nanargmax(sigma_b))
            # 只在比 Otsu 略严的位置取阈，避免浅墨丢失
            thr = int(min(ink, max(k + 10, 90)))
    prof = (gray < thr).sum(axis=1).astype(float)
    if prof.max() == 0:
        return []
    p0 = est_pitch_fft(prof)
    if p0 < 15:
        return []
    N0 = int(round(H / p0))
    if N0 < 2:
        return []
    best = None
    for N in range(max(2, N0 - 2), N0 + 3):
        pitch = H / float(N)
        if pitch < 15 or pitch > 800:
            continue
        for phase in range(0, int(pitch), 2):
            cuts = [int(phase + i * pitch) for i in range(N + 1)]
            cuts[0] = 0
            cuts[-1] = H
            sc = 0.0
            for a, b in zip(cuts[:-1], cuts[1:]):
                seg = prof[a:b]
                if len(seg):
                    sc += float(seg.min())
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
    return [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b - a >= 20]


def crop_glyph(cell, ink=None, center=None, half=None):
    """裁出字形：**双向**收紧到墨迹包围盒。

    竖排古籍相邻栏的字几乎相接，直接裁整格会把邻栏的字带进来
    （实测字宽 ≈ 栏距，邻字串入导致识别率骤降）。
    做法：在格内做 x 投影，找出**互不相连的墨块**，
    选其中**最完整**（宽高比合理、面积最大、位置居中）的一个，
    再做双向包围盒裁剪。
    """
    thr = 200 if ink is None else ink
    m = cell < thr
    if m.size == 0:
        return None
    hp = m.sum(axis=0)
    occupied = hp > 0
    runs = []
    s = None
    for i, v in enumerate(occupied):
        if v and s is None:
            s = i
        elif not v and s is not None:
            runs.append((s, i - 1))
            s = None
    if s is not None:
        runs.append((s, len(occupied) - 1))
    if not runs:
        return None
    if len(runs) == 1:
        seg = runs[0]
    else:
        # 评估每个墨块：宽高比接近 1（汉字）、面积大、尽量靠近中心
        W = cell.shape[1]
        best = None
        for r0, r1 in runs:
            w = r1 - r0 + 1
            sub = m[:, r0:r1 + 1]
            nz = np.where(sub.sum(axis=1) > 0)[0]
            if len(nz) == 0:
                continue
            h = nz[-1] - nz[0] + 1
            ratio = w / float(h)
            # 汉字宽高比通常 0.6~1.3；偏离则降权
            pen = 1.0
            if ratio > 1.6:
                pen = 1.6 / ratio
            elif ratio < 0.35:
                pen = ratio / 0.35
            c = (r0 + r1) / 2.0
            cdist = abs(c - (W / 2.0)) / max(1.0, W / 2.0)
            score = w * h * pen * (1.0 - 0.5 * cdist)
            if best is None or score > best[0]:
                best = (score, r0, r1)
        if best is None:
            seg = runs[0]
        else:
            seg = (best[1], best[2])
    lo, hi = seg
    sub = cell[:, lo:hi + 1]
    sm = sub < thr
    vp = sm.sum(axis=1)
    nzy = np.where(vp > 0)[0]
    if len(nzy) == 0:
        return None
    return sub[nzy[0]:nzy[-1] + 1, :]


def recognize_column(strip, per_line=5, ink=200, center=None):
    cells = split_cells(strip, ink=ink)
    w = strip.shape[1]
    ctr = (w / 2.0) if center is None else center
    half = (w / 4.0) if center is None else None
    glyphs = []
    for a, b in cells:
        c = crop_glyph(strip[a:b, :], ink=ink, center=ctr, half=half)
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


# --------------------------------------------------------------- 页处理

def page_columns(mask, frame, pitch_min=20, pitch_max=400):
    """整页 -> 栏 [(x0, x1, ink_ratio), ...]（含版心空栏）。"""
    top, bottom, left, right = frame
    band = mask[top:bottom + 1, left:right + 1]
    if band.size == 0:
        return []
    prof = band.sum(axis=0).astype(float)
    pitch, sup = VC.valley_pitch(prof, pitch_min, pitch_max)
    if pitch < pitch_min:
        return []
    W = band.shape[1]
    # 等距网格 + 谷对齐
    edges = [0]
    ps = np.convolve(prof, np.ones(7) / 7.0, mode="same")
    x = pitch
    while x < W:
        lo = max(1, int(x - pitch * 0.30))
        hi = min(W - 1, int(x + pitch * 0.30) + 1)
        if hi > lo:
            e = lo + int(np.argmin(ps[lo:hi]))
        else:
            e = int(x)
        edges.append(e)
        x += pitch
    edges.append(W - 1)
    edges = sorted(set(int(e) for e in edges))
    out = []
    H = bottom - top + 1
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a < 8:
            continue
        seg = mask[top:bottom + 1, left + a:left + b + 1]
        ratio = float(seg.sum()) / float(max(1, (b - a + 1) * H))
        out.append((left + a, left + b, ratio))
    return out


def process_page(g, ink=200, verbose=False):
    m = PL.binarize(g)
    fr = PL.find_frame(m)
    top, bottom, left, right = fr
    cols = page_columns(m, fr)
    # 空栏判据用**相对值**：同页墨量中位数的 1/4 以下视为空（版心/空白）
    if cols:
        meds = sorted(c[2] for c in cols)
        med = meds[len(meds) // 2]
        thresh = max(0.004, med * 0.22)
    else:
        thresh = 0.004
    raw = []
    for x0, x1, ratio in cols:
        if ratio < thresh:
            continue            # 版心/空栏
        strip = g[top:bottom + 1, x0:x1 + 1]
        s = strip[20:-16, :] if strip.shape[0] > 60 else strip
        if s.size == 0 or (s < ink).sum() < 120:
            continue
        txt, nch, sc = recognize_column(s, ink=ink)
        if not txt:
            continue
        raw.append(dict(text=txt, score=sc, chars=nch,
                        ox=float((x0 + x1) / 2), ink=ratio))
    # ---- 字数质量筛选 --------------------------------------------
    # 正文栏的字数应高度一致（刻本/石印本每栏字数固定）。
    # 切字 pitch 估错的栏会明显偏多（两个格并一个）或偏少（漏切）。
    items = raw
    if len(raw) >= 5:
        ns = sorted(r["chars"] for r in raw)
        nmed = ns[len(ns) // 2]
        lo = max(4, int(nmed * 0.55))
        hi = int(nmed * 1.45)
        keep = [r for r in raw if lo <= r["chars"] <= hi]
        # 若筛得太狠（<半数），说明众数不可靠，放弃筛选
        if len(keep) >= max(3, len(raw) // 2):
            items = keep
    return items, fr, cols


def render_pdf_page(doc, pno, dpi=None):
    """渲染 PDF 页为灰度图。

    dpi=None 时用**原生分辨率**（不放大）：
    内嵌扫描图只有 1920x1592 时，强行按 400dpi 渲染会插值出
    伪影，显著降低 OCR 识别率。
    """
    import fitz
    pg = doc[pno]
    if dpi is None:
        # 用**内嵌扫描图的宽度**换算 dpi，避免放大插值
        wmax = 0
        for x in pg.get_images(full=True):
            w, h = x[2], x[3]
            if w and h and w * h > wmax:
                wmax = w * h
                wref = w
        rect = pg.rect
        if wmax and rect.width:
            dpi = int(max(72, min(600, wref / rect.width * 72)))
        else:
            dpi = 300
    pix = pg.get_pixmap(dpi=dpi)
    a = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
        pix.height, pix.width, pix.n)
    if a.ndim == 3:
        return a[:, :, 0]
    return a


if __name__ == "__main__":
    import fitz
    PDF = (r"D:\文稿夹\新书\再造天\版本二·NLC锦章书局石印本（绘图本）"
           r"\01_再造天_第一冊.pdf")
    d = fitz.open(PDF)
    for pno in [int(x) for x in sys.argv[1:]] or [18]:
        t0 = time.time()
        g = render_pdf_page(d, pno)
        items, fr, cols = process_page(g)
        print("== p%d %.1fs frame=%s cols=%d items=%d"
              % (pno, time.time() - t0, fr, len(cols), len(items)))
        for it in items:
            print("   x=%-7.0f n=%-3d sc=%.2f ink=%.2f %s"
                  % (it["ox"], it["chars"], it["score"], it["ink"], it["text"]))
