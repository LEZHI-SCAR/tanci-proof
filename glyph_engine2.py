"""字形引擎 v2 —— 复用 ocr_conf 的栏框坐标，避免重复跑 OCR。

流程：
  1. 读取 ocr_conf/pXXXX.json 取得每栏的文本与框坐标（scale 2.4 坐标）
  2. 以 scale 4.0 重新渲染该页（0.15 秒）
  3. 按栏框坐标换算到新分辨率，裁出栏条带
  4. 栏内用墨迹列投影切出单字
  5. 归一化为 32x32

若 ocr_conf 缺失该页，则退化为运行检测+识别。
"""
import os, json, re, sys
import numpy as np
import cv2
import pypdfium2 as pdfium

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PDF = r"D:\文稿夹\新书\繡像筆生花-邱心如.pdf"
CONF = os.path.join(BASE, "ocr_conf")
HAN_RE = re.compile(r"[\u3400-\u9fff]")
GSIZE = 32
CONF_SCALE = 2.4
WORK_SCALE = 4.0


def split_by_ink(gray, n_chars):
    prof = (gray < 150).sum(axis=0)
    runs = []
    inrun = False
    for i, v in enumerate(prof):
        if v > 0 and not inrun:
            start = i; inrun = True
        elif v == 0 and inrun:
            runs.append((start, i)); inrun = False
    if inrun:
        runs.append((start, len(prof)))
    if not runs:
        return None
    if len(runs) == n_chars:
        return list(runs)
    if len(runs) < n_chars:
        widths = [b - a for a, b in runs]
        need = n_chars - len(runs)
        order = sorted(range(len(runs)), key=lambda i: -widths[i])
        extra = {}
        for k in range(need):
            i = order[k % len(order)]
            extra[i] = extra.get(i, 0) + 1
        out = []
        for i, (a, b) in enumerate(runs):
            k = extra.get(i, 0)
            if k:
                w = (b - a) / (k + 1)
                for j in range(k + 1):
                    x0 = int(a + j * w); x1 = int(a + (j + 1) * w)
                    out.append((x0, max(x0 + 1, x1)))
            else:
                out.append((a, b))
        return out if len(out) == n_chars else None
    while len(runs) > n_chars:
        gaps = [(runs[i+1][0] - runs[i][1], i) for i in range(len(runs) - 1)]
        gaps.sort()
        _, i = gaps[0]
        runs[i] = (runs[i][0], runs[i+1][1])
        del runs[i+1]
    return list(runs)


def norm_glyph(img):
    """栏条带沿 x 延伸；因整页曾旋转 90°，切出的一字是【横躺】的。
    需顺时针再转 90° 使其竖立，然后提取【网格密度特征】（对印刷差异稳健）。

    特征：8x8 网格内墨迹密度 + 4 方向投影，拼接为 68 维向量。
    比像素相关更能容忍墨色浓淡、轻微位移与断笔。
    """
    if img is None or img.size == 0:
        return None
    img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    g = cv2.GaussianBlur(img, (3, 3), 0)
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    ys, xs = np.where(bw > 0)
    if len(xs) < 4:
        return None
    crop = bw[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    if h < 4 or w < 4:
        return None
    # 等比缩放到 48x48 画布并居中
    S = 48
    s = S * 0.88 / max(h, w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    rs = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((S, S), np.uint8)
    oy, ox = (S - nh) // 2, (S - nw) // 2
    canvas[oy:oy + nh, ox:ox + nw] = rs
    f = canvas.astype(np.float32) / 255.0
    # 8x8 网格密度
    G = 8
    gh, gw = S // G, S // G
    dens = np.zeros((G, G), np.float32)
    for i in range(G):
        for j in range(G):
            dens[i, j] = f[i*gh:(i+1)*gh, j*gw:(j+1)*gw].mean()
    # 行列投影
    rp = f.sum(axis=1) / S
    cp = f.sum(axis=0) / S
    feat = np.concatenate([dens.ravel(), rp, cp]).astype(np.float32)
    return feat


class GlyphEngineV2:
    def __init__(self):
        self.pdf = pdfium.PdfDocument(PDF)
        self._cache = {}

    def page_glyphs(self, page_no):
        """page_no: 1-based。返回 [(char, glyph|None, score)]"""
        if page_no in self._cache:
            return self._cache[page_no]
        cf = os.path.join(CONF, f"p{page_no:04d}.json")
        if not os.path.exists(cf):
            self._cache[page_no] = []
            return []
        d = json.load(open(cf, encoding="utf-8"))
        items = d.get("items", [])
        if not items:
            self._cache[page_no] = []
            return []
        pil = self.pdf[page_no - 1].render(scale=WORK_SCALE).to_pil().convert("L")
        rot = np.array(pil.rotate(90, expand=True))
        H, W = rot.shape
        k = WORK_SCALE / CONF_SCALE
        out = []
        for it in items:
            text = it["text"]
            if not text:
                continue
            # ocr_conf 中坐标基于旋转后图像（rx0..rx1 为 x 范围，ry0..ry1 为 y 范围）
            x0 = max(0, int(it["rx0"] * k)); x1 = min(W, int(it["rx1"] * k))
            y0 = max(0, int(it["ry0"] * k)); y1 = min(H, int(it["ry1"] * k))
            if x1 - x0 < 4 or y1 - y0 < 4:
                for c in text:
                    out.append((c, None, it["score"]))
                continue
            strip = rot[y0:y1, x0:x1]
            segs = split_by_ink(strip, len(text))
            if segs is None:
                for c in text:
                    out.append((c, None, it["score"]))
                continue
            for c, (sx0, sx1) in zip(text, segs):
                sub = strip[:, max(0, sx0):max(sx0 + 1, sx1)]
                out.append((c, norm_glyph(sub), it["score"]))
        self._cache[page_no] = out
        return out


if __name__ == "__main__":
    eg = GlyphEngineV2()
    import time
    t0 = time.time()
    gl = eg.page_glyphs(51)
    n = sum(1 for _, g, _ in gl if g is not None)
    print(f"p51: {len(gl)} 字, 字形 {n}, 耗时 {time.time()-t0:.2f}s")
    print("前40字:", "".join(c for c, _, _ in gl[:40]))
    t0 = time.time()
    for p in range(60, 80):
        eg.page_glyphs(p)
    print(f"20页耗时 {time.time()-t0:.2f}s -> 全书约 {(time.time()-t0)/20*1319/60:.0f} 分钟")
