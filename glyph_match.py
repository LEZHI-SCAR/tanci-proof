"""字形模板匹配纠错 —— 基于本书真实印刷字形。

原理：
  OCR 错误源于字形混淆。若能取到每个字的【实际字形图像】，与候选字的
  参考字形做形状比对，即可直接判断"这个字被认错了"。

  参考字形来源：本书中该字【识别置信度高的其他出现位置】的字形。
  即：先收集全书每字的"可信字形"（来自高置信度栏），再对新字形做最近邻匹配。

步骤：
  1. 对每页渲染图像，按栏切出单字图（竖排等宽）
  2. 用 OCR 文本 + 栏框定位每字在栏内的位置（等分 + 对齐校正）
  3. 收集每字的多个字形样本
  4. 对每个字形，找形状最接近的其他候选字，判断是否更可能是那个字
"""
import os, json, sys, math
import numpy as np
import cv2
import pypdfium2 as pdfium
from rapidocr_onnxruntime import RapidOCR

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PDF = r"D:\文稿夹\新书\繡像筆生花-邱心如.pdf"
MDIR = os.path.join(BASE, "models")
SCALE = 3.2

HAN = None


def is_han(ch):
    import re
    return bool(re.match(r"[\u3400-\u9fff]", ch))


def split_char_boxes(text, box_w, box_h):
    """竖排等宽：按每字宽度均分栏宽（去掉标点，标点占位更窄）。
    返回 [(char, x0, x1)] 相对于栏的横向坐标（在旋转后的坐标系）。
    """
    chars = [c for c in text]
    if not chars:
        return []
    # 权重：汉字 1.0，标点 0.5
    weights = []
    for c in chars:
        w = 1.0 if is_han(c) else 0.55
        weights.append(w)
    total = sum(weights)
    out = []
    acc = 0.0
    for c, w in zip(chars, weights):
        x0 = acc / total * box_w
        x1 = (acc + w) / total * box_w
        out.append((c, x0, x1))
        acc += w
    return out


def norm_glyph(img, size=32):
    """把单字图归一化为 size x size 的灰度图（居中、等高、归一化）"""
    if img is None or img.size == 0:
        return None
    # 去噪 + 二值化
    g = cv2.GaussianBlur(img, (3, 3), 0)
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ys, xs = np.where(bw > 0)
    if len(xs) == 0:
        return None
    crop = bw[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    s = size * 0.8 / max(h, w)
    nh, nw = max(1, int(h * s)), max(1, int(w * s))
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size), np.uint8)
    oy = (size - nh) // 2
    ox = (size - nw) // 2
    canvas[oy:oy + nh, ox:ox + nw] = crop
    return canvas.astype(np.float32) / 255.0


def shape_dist(a, b):
    """形状距离：归一化互相关 + 像素 L1"""
    av = a.ravel() - a.mean()
    bv = b.ravel() - b.mean()
    denom = (np.linalg.norm(av) * np.linalg.norm(bv))
    corr = float(av @ bv / denom) if denom > 0 else 0.0
    l1 = float(np.abs(a - b).mean())
    return 1.0 - corr + 2.0 * l1


if __name__ == "__main__":
    # 可行性验证：取 p0051 的第一栏，切出单字并打印
    engine = RapidOCR(
        det_model_path=os.path.join(MDIR, "ch_PP-OCRv4_det_infer.onnx"),
        rec_model_path=os.path.join(MDIR, "ch_PP-OCRv4_rec_infer.onnx"),
    )
    pdf = pdfium.PdfDocument(PDF)
    pil = pdf[50].render(scale=SCALE).to_pil().convert("RGB")
    W, H = pil.size
    rot = pil.rotate(90, expand=True)
    bgr = cv2.cvtColor(np.array(rot), cv2.COLOR_RGB2BGR)
    result, _ = engine(bgr)
    print("页面尺寸:", W, H, " 检测到", len(result), "栏")
    for k, (box, text, score) in enumerate(result[:4]):
        xs = [p[0] for p in box]; ys = [p[1] for p in box]
        rx0, ry0, rx1, ry1 = min(xs), min(ys), max(xs), max(ys)
        sc = float(score) if not isinstance(score, str) else float(score)
        print(f"  栏{k}: score={sc:.3f} 旋转坐标 x[{rx0:.0f},{rx1:.0f}] y[{ry0:.0f},{ry1:.0f}] 文本={text[:24]}")
    # 切第一个栏的单字
    box, text, score = result[0]
    xs = [p[0] for p in box]; ys = [p[1] for p in box]
    rx0, ry0, rx1, ry1 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
    strip = bgr[ry0:ry1, rx0:rx1]
    print("  栏条带尺寸:", strip.shape)
    cb = split_char_boxes(text, rx1 - rx0, ry1 - ry0)
    print("  切出字符数:", len(cb), "文本长度:", len(text))
    tiles = []
    for c, x0, x1 in cb[:12]:
        sub = strip[:, int(x0):max(int(x1), int(x0) + 1)]
        g = norm_glyph(cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY))
        tiles.append((c, g))
    # 拼图
    canv = np.zeros((32 * 3, 32 * 12), np.uint8)
    for i, (c, g) in enumerate(tiles):
        if g is None:
            continue
        r, cc = divmod(i, 12)
        canv[r * 32:(r + 1) * 32, cc * 32:(cc + 1) * 32] = (1 - g * 255).astype(np.uint8)
    cv2.imwrite("title_pages/glyph_tiles.png", canv)
    print("  已保存字形切片预览: title_pages/glyph_tiles.png")
    print("  首12字:", [c for c, _ in tiles])
