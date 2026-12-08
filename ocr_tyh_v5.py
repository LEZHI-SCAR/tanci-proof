# -*- coding: utf-8 -*-
"""《天雨花》刻本 OCR 管线 v5 —— 版框裁剪 + 谷值切栏 + 等距补栏。

v4 遗留问题
-----------
p5 切出 7 栏，但第 6 栏宽 906px（应为 ~280px）——说明右侧有 3 栏未被分开。
原因：右侧几栏之间的留白更窄，谷值未达阈值。

v5 改进：**等距补栏**
---------------------
刻本栏宽是**严格等距**的（此书 ~275px/栏，10 栏）。
所以：
  1. 用谷值检测找出**可靠的**栏界（至少 3 个）
  2. 估计栏距 = 相邻可靠栏界的平均间距
  3. 把右侧未分开的区域按栏距**等距切分**补齐
  4. 再按墨量过滤空栏

这比调阈值稳健得多 —— 阈值是全局的，而栏距是版式的内在属性。
"""
import os, sys, json, time, argparse

import numpy as np
from PIL import Image
import cv2

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

import book_registry as REG

MDIR = os.path.join(BASE, "models")
WORK = os.path.join(BASE, "books", "tianyuhua_jie")
IMG = os.path.join(WORK, "img")
OCR = os.path.join(WORK, "ocr")
LOG = os.path.join(WORK, "ocr_log.jsonl")

INK = 150
_engine = None


def get_engine():
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _engine = RapidOCR(
            det_model_path=os.path.join(MDIR, "ch_PP-OCRv4_det_infer.onnx"),
            rec_model_path=os.path.join(MDIR, "ch_PP-OCRv4_rec_infer.onnx"),
        )
    return _engine


def find_frame(gray):
    """找版框：上下横贯黑线 + 右界栏。返回 (top, bottom, left, right)。

    实测（天雨花各页）：
      p3  只有上框线（804-813），无下框线 -> 底边用「墨迹最低行」兜底
      p6  上下框线都有，但**无竖界栏** -> 左右边用「墨迹最外列」兜底
      p5/p7 框线齐全
    所以每条边都要有兜底，不能依赖某一条一定存在。
    """
    H, W = gray.shape
    ink = gray < INK
    rows = ink.sum(axis=1)
    cols = ink.sum(axis=0)

    def group(v):
        out = []
        for x in v:
            if out and x - out[-1][-1] <= 6:
                out[-1].append(x)
            else:
                out.append([x])
        return out

    rg = group(np.where(rows > W * 0.60)[0])
    cg = group(np.where(cols > H * 0.55)[0])

    # 上下边：取最上/最下两组框线；缺一则用墨迹范围兜底
    if len(rg) >= 2:
        top, bottom = rg[0][0], rg[-1][-1]
    elif len(rg) == 1:
        top = rg[0][0]
        # 下边：框线以下仍有墨（如题签），取最后一个有墨行
        nz = np.where(rows[top:] > W * 0.02)[0]
        bottom = top + nz[-1] if len(nz) else H - 1
    else:
        nz = np.where(rows > W * 0.02)[0]
        if len(nz) == 0:
            return 0, H - 1, 0, W - 1
        top, bottom = nz[0], nz[-1]

    # 左右边：竖界栏；缺失时用墨迹最外列兜底
    if cg:
        right = cg[-1][-1]
        left = cg[0][0]
        if right - left < W * 0.5:
            left = 0
    else:
        nz = np.where(cols > 0)[0]
        if len(nz) == 0:
            left, right = 0, W - 1
        else:
            left, right = nz[0], nz[-1]

    # 版框内不应有大片空白边距
    if right - left < W * 0.4:
        left, right = 0, W - 1
    return int(top), int(bottom), int(left), int(right)


def find_valleys_low(prof, ratio=0.30, min_width=8, max_width=110):
    """找「低墨量簇」（栏间空隙）。返回簇中心列表。

    实测 p5：栏界处的墨量低谷宽度可达 80px（斜体/淡墨导致边界模糊），
    所以 max_width 取 110（原 60 会漏掉 x≈1940、x≈2220 两个真栏界）。
    """
    thr = prof.mean() * ratio
    low = prof <= thr
    runs = []
    s = None
    for i, v in enumerate(low):
        if v and s is None:
            s = i
        elif not v and s is not None:
            runs.append((s, i)); s = None
    if s is not None:
        runs.append((s, len(low)))
    out = []
    for a, b in runs:
        if min_width <= b - a <= max_width:
            out.append((a + b) // 2)
    return out


def find_borders(band):
    """在版框内找**竖直界栏**（栏与栏之间的细竖线）。

    返回界栏的 x 位置列表（band 内坐标）。

    识别方法：竖直界栏是**细长的高对比竖线**，
    在 band 内的连续墨迹长度 > 版框高的 85%，但宽度只有几像素。
    与「右界栏」的区别：右界栏在版框外缘，界栏在内部。

    实测：p7/p4 等页有清晰界栏，p5 无界栏（只有留白分隔）。
    """
    ink = band < INK
    H = band.shape[0]
    if H < 100:
        return []
    # 每列的最长连续墨迹
    best = np.zeros(band.shape[1], dtype=int)
    col_has = ink.any(axis=0)
    idx = np.where(col_has)[0]
    for x in idx:
        col = ink[:, x]
        # 用差分求连续段
        d = np.diff(np.concatenate(([0], col.view(np.int8), [0])))
        starts = np.where(d == 1)[0]
        ends = np.where(d == -1)[0]
        if len(starts):
            best[x] = int((ends - starts).max())
    thr = H * 0.85
    cands = np.where(best >= thr)[0]
    if len(cands) == 0:
        return []
    # 聚类（每条线占几像素）
    groups = []
    for x in cands:
        if groups and x - groups[-1][-1] <= 4:
            groups[-1].append(x)
        else:
            groups.append([x])
    return [int(round(sum(g) / len(g))) for g in groups]


def find_columns(gray, frame):
    """版框内 -> 栏的 x 区间列表。

    三级策略：
      1. **界栏检测**（有竖线时最准）：直接用界栏切栏
      2. **谷值检测 + 等距补栏**（无界栏时）：墨量低谷找栏界，
         再按栏距等距加密（含从右边界反向推算）
    """
    top, bottom, left, right = frame
    band = gray[top:bottom + 1, left:right + 1]
    if band.size == 0:
        return []
    ink = band < INK
    prof = ink.sum(axis=0)
    h = band.shape[0]
    n = len(prof)
    if n < 40:
        return []

    # ---- 策略 1：界栏 ----
    borders = find_borders(band)
    if len(borders) >= 3:
        bounds = [0] + [b for b in borders if 0.02 * n < b < 0.98 * n] + [n]
        bounds = sorted(set(bounds))
        out = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a < 60:
                continue
            seg = prof[a:b]
            if seg.max() < h * 0.05:
                continue
            out.append((left + a, left + b))
        if len(out) >= 3:
            return out

    # ---- 策略 2：谷值 + 等距 ----
    centers = find_valleys_low(prof)
    centers = sorted(centers)
    merged = []
    for c in centers:
        if merged and c - merged[-1] < 60:
            merged[-1] = (merged[-1] + c) // 2
        else:
            merged.append(c)

    pitch = 0
    if len(merged) >= 3:
        gaps = [b - a for a, b in zip(merged[:-1], merged[1:])]
        good = [g for g in gaps if 150 <= g <= 420]
        if good:
            pitch = int(np.median(good))

    if pitch > 0:
        dense = []
        for a, b in zip(merged[:-1], merged[1:]):
            dense.append(a)
            k = int(round((b - a) / pitch))
            for j in range(1, k):
                cand = a + j * pitch
                if 0.03 * n < cand < 0.97 * n:
                    dense.append(cand)
        dense.append(merged[-1])
        merged = sorted(set(dense))

        if merged:
            right_gap = n - merged[-1]
            k = int(round(right_gap / pitch))
            for j in range(1, k):
                cand = n - j * pitch
                if 0.03 * n < cand < 0.97 * n and \
                        all(abs(cand - m) > pitch * 0.6 for m in merged):
                    merged.append(cand)
            merged = sorted(set(merged))

    bounds = [0] + [c for c in merged if 0.03 * n < c < 0.97 * n] + [n]
    bounds = sorted(set(bounds))
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 60:
            continue
        seg = prof[a:b]
        if seg.max() < h * 0.05:
            continue
        out.append((left + a, left + b))
    return out


def recognize_strip(strip, upscale=2.0):
    """识别一条竖排文字。strip: (h, w) 灰度。返回 [(text, score)]。

    关键实测（p5，肉眼可辨「間聞之轂喻又使茶熟香温風微月…」）：
    1. **跳过 DB 检测，直接用 rec 模型**（use_det=False）效果最好：
         栏1 -> '自欲春之然盖五藏一宵蕉'（11 字完整）
         栏7 -> '曹娥之志行深可又谢庭稍有'（11 字完整）
       而走 DB 检测的整栏（3500x272 超长行）**必然返回空**。
    2. **放大 2 倍**提升准确率（淡印页笔画细）：
         原图   '之北造道参性州珠危楼恩'
         放大2x '之礼達道参軍性你休寫危樓恩'
    3. **不要做二值化/形态学**：自适应阈值与闭运算都让结果全空。
    4. rec 模型对**极端长宽比**敏感：整栏（11 字，约 7000x580）有时返回 None。
       对策：按字数切成 2 段分别识别再拼接。
    """
    if strip.size == 0 or strip.shape[1] < 10:
        return []
    if upscale and upscale != 1.0:
        strip = cv2.resize(strip, None, fx=upscale, fy=upscale,
                           interpolation=cv2.INTER_CUBIC)

    # 估算字高（沿栏高方向）
    ink_rows = (strip < INK).sum(axis=1)
    n_rows = int((ink_rows > 0).sum())
    if n_rows < 20:
        return []
    runs = []
    s = None
    for i, v in enumerate(ink_rows > 0):
        if v and s is None:
            s = i
        elif not v and s is not None:
            runs.append((s, i)); s = None
    if s is not None:
        runs.append((s, len(ink_rows)))
    if len(runs) >= 4:
        centers = [(a + b) // 2 for a, b in runs]
        gaps = [c2 - c1 for c1, c2 in zip(centers[:-1], centers[1:]) if c2 > c1]
        char_h = int(np.median(gaps)) if gaps else max(20, n_rows // 11)
    else:
        char_h = max(20, n_rows // 11)
    char_h = max(24, char_h)

    eng = get_engine()
    n_chars = max(1, int(round(n_rows / float(char_h))))

    def rec_once(seg):
        rot = np.rot90(seg, 1)
        rot = cv2.copyMakeBorder(rot, 14, 14, 28, 28,
                                 cv2.BORDER_CONSTANT, value=255)
        bgr = cv2.cvtColor(rot, cv2.COLOR_GRAY2BGR)
        res, _ = eng(bgr, use_det=False, use_cls=False)
        if not res:
            return []
        out = []
        for item in res:
            text = item[1]
            score = item[2]
            if isinstance(score, str):
                score = 1.0
            if text and text.strip():
                out.append((text.strip(), float(score)))
        return out

    out = []
    # 先试整栏
    whole = rec_once(strip)
    if whole:
        return whole

    # 整栏失败 -> 按字数切段（2 段）
    n_seg = 2 if n_chars >= 8 else 1
    step = max(1, strip.shape[0] // n_seg)
    y = 0
    while y < strip.shape[0]:
        y2 = min(strip.shape[0], y + step)
        seg = strip[y:y2, :]
        if seg.size and (seg < INK).sum() >= 60:
            out.extend(rec_once(seg))
        y = y2
    if out:
        return out

    # 再失败 -> 逐字切（用墨迹簇边界，保证不切坏字）
    out = []
    for (a, b) in runs:
        seg = strip[max(0, a - 4):b + 4, :]
        if seg.size and (seg < INK).sum() >= 40:
            out.extend(rec_once(seg))
    return out


def ocr_page(png_path):
    pil = Image.open(png_path).convert("L")
    gray = np.array(pil)
    H, W = gray.shape
    frame = find_frame(gray)
    top, bottom, left, right = frame
    cols = find_columns(gray, frame)
    if not cols:
        cols = [(left, right)]

    items = []
    for (x0, x1) in cols:
        strip = gray[top:bottom + 1, x0:x1]
        if strip.size == 0 or (strip < INK).sum() < 200:
            continue
        # 去掉上下框线余量
        s = strip[25:-25, :] if strip.shape[0] > 60 else strip
        for text, score in recognize_strip(s):
            items.append(dict(text=text, score=score,
                              ox=float((x0 + x1) / 2), oy=float((top + bottom) / 2),
                              rx0=0, ry0=0, rx1=x1 - x0, ry1=bottom - top,
                              oy0=0, oy1=x1 - x0))
    return items, W, H, len(cols), frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start", type=int, default=1)
    ap.add_argument("end", type=int, default=10 ** 9)
    ap.add_argument("--scale", type=float, default=1.6)
    args = ap.parse_args()

    os.makedirs(IMG, exist_ok=True)
    os.makedirs(OCR, exist_ok=True)
    spec = REG.build_registry()[0][0]
    src = REG.DjvuSource(spec)
    pages = src.list_pages()
    print("总页数: %d" % len(pages), flush=True)

    t0 = time.time(); done = 0
    logf = open(LOG, "a", encoding="utf-8")
    for g, path, i in pages:
        g1 = g + 1
        if g1 < args.start or g1 > args.end:
            continue
        out = os.path.join(OCR, "p%04d.json" % g1)
        if os.path.exists(out):
            continue
        png = os.path.join(IMG, "p%05d.png" % g1)
        try:
            if not os.path.exists(png):
                src.render(path, i, png, scale=args.scale)
            items, W, H, ncol, frame = ocr_page(png)
            with open(out, "w", encoding="utf-8") as f:
                json.dump({"page": g1, "W": W, "H": H, "items": items,
                           "dropped": [], "cols": ncol,
                           "frame": list(frame)}, f, ensure_ascii=False)
            logf.write(json.dumps({"p": g1, "items": len(items),
                                   "cols": ncol}, ensure_ascii=False) + "\n")
            logf.flush()
            done += 1
            print("p%d  栏%d  项%d  %.0fs" % (g1, ncol, len(items),
                                              time.time() - t0), flush=True)
        except Exception as e:
            logf.write(json.dumps({"p": g1, "error": repr(e)},
                                  ensure_ascii=False) + "\n")
            logf.flush()
            print("!! p%d %r" % (g1, e), flush=True)
    print("ALL DONE: %d 页  %.1f min" % (done, (time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
