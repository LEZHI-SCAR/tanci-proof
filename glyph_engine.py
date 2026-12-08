"""字形模板匹配引擎 —— 用本书真实印刷字形做纠错判别。

流程：
  1. 渲染页面（高分辨率），旋转 90° 使竖排变横排
  2. OCR 检测栏框 + 识别文本
  3. 对每栏用【墨迹列投影】精确切分单字，段数应等于字数
  4. 归一化每个字形为 32x32
  5. 建立字形库：字 -> 多个字形样本（来自高置信度栏）
  6. 对每个字形，在字形库中找形状最近的字；若"别的字"明显更近，则判为误识

这是纯几何判别，不依赖语言模型，对形近字特别有效。
"""
import os, json, sys, re, time, pickle
import numpy as np
import cv2
import pypdfium2 as pdfium
from rapidocr_onnxruntime import RapidOCR

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PDF = r"D:\文稿夹\新书\繡像筆生花-邱心如.pdf"
MDIR = os.path.join(BASE, "models")
HAN_RE = re.compile(r"[\u3400-\u9fff]")
GSIZE = 32


def is_han(ch):
    return bool(HAN_RE.match(ch))


def split_by_ink(strip_gray, n_chars, min_gap=1):
    """按墨迹列投影把栏条带切成 n_chars 段。
    返回 [(x0,x1), ...] 或 None（无法可靠切分）。"""
    prof = (strip_gray < 150).sum(axis=0)
    runs = []
    inrun = False
    for i, v in enumerate(prof):
        if v > 0 and not inrun:
            start = i; inrun = True
        elif v == 0 and inrun:
            runs.append((start, i)); inrun = False
    if inrun:
        runs.append((start, len(prof)))

    W = len(prof)
    if not runs:
        return None
    if len(runs) == n_chars:
        return [(a, b) for a, b in runs]
    if len(runs) < n_chars:
        # 段数不足：在最宽的段内按字宽等分补切
        widths = [b - a for a, b in runs]
        need = n_chars - len(runs)
        # 优先在宽度明显大于字宽的段内补切
        avg = W / n_chars
        order = sorted(range(len(runs)), key=lambda i: -widths[i])
        extra = {}
        for k in range(need):
            i = order[k % len(order)]
            a, b = runs[i]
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

    # 段数多于字数：优先在窄间隙处合并
    while len(runs) > n_chars:
        gaps = [(runs[i+1][0] - runs[i][1], i) for i in range(len(runs) - 1)]
        gaps.sort()
        _, i = gaps[0]
        runs[i] = (runs[i][0], runs[i+1][1])
        del runs[i+1]
    return [(a, b) for a, b in runs]


def norm_glyph(img):
    if img is None or img.size == 0:
        return None
    g = cv2.GaussianBlur(img, (3, 3), 0)
    # 双阈值：保留淡墨，抑制噪点
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # 闭运算连接笔画断裂
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    ys, xs = np.where(bw > 0)
    if len(xs) < 4:
        return None
    crop = bw[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    if h < 4 or w < 4:
        return None
    s = GSIZE * 0.86 / max(h, w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((GSIZE, GSIZE), np.uint8)
    oy = (GSIZE - nh) // 2
    ox = (GSIZE - nw) // 2
    canvas[oy:oy + nh, ox:ox + nw] = crop
    return canvas.astype(np.float32) / 255.0


def shape_dist(a, b):
    av = a.ravel() - a.mean()
    bv = b.ravel() - b.mean()
    dn = np.linalg.norm(av) * np.linalg.norm(bv)
    corr = float(av @ bv / dn) if dn > 0 else 0.0
    l1 = float(np.abs(a - b).mean())
    return 1.0 - corr + 2.0 * l1


class GlyphExtractor:
    def __init__(self, scale=6.0):
        self.engine = RapidOCR(
            det_model_path=os.path.join(MDIR, "ch_PP-OCRv4_det_infer.onnx"),
            rec_model_path=os.path.join(MDIR, "ch_PP-OCRv4_rec_infer.onnx"))
        self.pdf = pdfium.PdfDocument(PDF)
        self.scale = scale

    def page_glyphs(self, page_index):
        """返回 [(text_char, glyph_array_or_None, score)] 按栏内顺序"""
        pil = self.pdf[page_index].render(scale=self.scale).to_pil().convert("RGB")
        rot = pil.rotate(90, expand=True)
        bgr = cv2.cvtColor(np.array(rot), cv2.COLOR_RGB2BGR)
        result, _ = self.engine(bgr)
        out = []
        for box, text, score in (result or []):
            sc = float(score) if not isinstance(score, str) else float(score)
            xs = [p[0] for p in box]; ys = [p[1] for p in box]
            rx0, ry0, rx1, ry1 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
            gray = cv2.cvtColor(bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2GRAY)
            chars = list(text)
            if not chars:
                continue
            segs = split_by_ink(gray, len(chars))
            if segs is None:
                for c in chars:
                    out.append((c, None, sc))
                continue
            for c, (x0, x1) in zip(chars, segs):
                sub = gray[:, max(0, x0):max(x0 + 1, x1)]
                out.append((c, norm_glyph(sub), sc))
        return out


if __name__ == "__main__":
    ex = GlyphExtractor()
    t0 = time.time()
    gl = ex.page_glyphs(50)
    print("p51 提取字数:", len(gl), " 有字形:", sum(1 for _, g, _ in gl if g is not None),
          " 耗时 %.1fs" % (time.time() - t0))
    # 拼图预览
    tiles = [(c, g) for c, g, _ in gl[:30] if g is not None]
    cols = 15
    rows = (len(tiles) + cols - 1) // cols
    canv = np.zeros((GSIZE * rows, GSIZE * cols), np.uint8)
    for i, (c, g) in enumerate(tiles):
        r, cc = divmod(i, cols)
        canv[r * GSIZE:(r + 1) * GSIZE, cc * GSIZE:(cc + 1) * GSIZE] = (1 - g * 255).astype(np.uint8)
    cv2.imwrite("title_pages/glyphs_p51.png", canv)
    print("字形:", "".join(c for c, _ in tiles))
    print("预览: title_pages/glyphs_p51.png")
