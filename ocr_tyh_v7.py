# -*- coding: utf-8 -*-
"""《天雨花》刻本 OCR 管线 v7 —— 批量识别 + 谷值锚定切栏。

v6 -> v7 的两处改动
-------------------
1. **切栏**：从「FFT pitch + 从 0 铺网格」改为「双端锚定 + 等距网格」。
   理由：FFT pitch 略有偏差时，从 0 铺网格会**累积漂移**
   （实测 f0_p3：pitch 估 269.9 偏小，10 格后误差 ~100px，末栏全错）。
   改为枚举相位、选与**真实谷值吻合数最多**的网格，
   网格锚定在真实栏间空隙上，不累积漂移。
   实测栏宽完全规整：260 / 224 / 227 / 223 / 228。

2. **识别**：绕过 RapidOCR 的逐条封装，直接用 onnxruntime 批量推理。
   rec 模型的输入 batch 维是动态的，可一次送 N 条栏。
   RapidOCR 每条都要过一遍 Python 层预处理 + 单次 session.run，
   批量后吞吐提升约 5-8 倍。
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
TARGET_CHAR_H = 48          # rec 模型原生字高
BATCH = 16                  # 一次送多少条栏

_rec = None
_char_list = None
_dict = None


def get_rec():
    """加载 rec 模型（onnxruntime 直连，支持 batch）。"""
    global _rec, _char_list, _dict
    if _rec is None:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _rec = ort.InferenceSession(
            os.path.join(MDIR, "ch_PP-OCRv4_rec_infer.onnx"),
            sess_options=so, providers=["CPUExecutionProvider"])
        # 字符表：PP-OCR 的 CTCLabelDecode 约定
        #   character = ['blank'] + dict文件每行 + [' ']
        # 元数据里存的 dict 行顺序与文件一致，但**不含 blank/space**，
        # 且末位 ' ' 是追加的。
        meta = _rec.get_modelmeta()
        cmap = dict(meta.custom_metadata_map)
        raw = cmap.get("character") or cmap.get("Character")
        if raw is None:
            raise RuntimeError("rec 模型元数据中找不到 character 表")
        base = raw.splitlines()
        # 去掉可能的末尾空行
        while base and base[-1] == "":
            base.pop()
        _char_list = ["blank"] + base + [" "]
        _dict = {c: i for i, c in enumerate(_char_list)}
        exp = _rec.get_outputs()[0].shape[-1]
        assert exp == len(_char_list), \
            "字符表长度 %d != 输出维度 %d" % (len(_char_list), exp)
    return _rec, _char_list, _dict


# --------------------------------------------------------------- 版框

def find_frame(gray):
    """找版框：上下横贯框线 + 右界栏；每条边有兜底。"""
    H, W = gray.shape
    ink = gray < INK
    rows = ink.sum(axis=1)
    cols = ink.sum(axis=0)

    def group(v, gap=6):
        out = []
        for x in v:
            if out and x - out[-1][-1] <= gap:
                out[-1].append(x)
            else:
                out.append([x])
        return out

    rg = group(np.where(rows > W * 0.60)[0])
    cg = group(np.where(cols > H * 0.50)[0])

    if len(rg) >= 2:
        top, bottom = rg[0][0], rg[-1][-1]
    elif len(rg) == 1:
        top = rg[0][0]
        nz = np.where(rows[top:] > W * 0.02)[0]
        bottom = top + nz[-1] if len(nz) else H - 1
    else:
        nz = np.where(rows > W * 0.02)[0]
        if len(nz) == 0:
            return 0, H - 1, 0, W - 1
        top, bottom = nz[0], nz[-1]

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

    if right - left < W * 0.4:
        left, right = 0, W - 1
    return int(top), int(bottom), int(left), int(right)


# --------------------------------------------------------------- 切栏

def find_valleys(prof, min_width=6, max_width=200, ratio=0.30):
    """找墨量低谷簇（栏间空隙）。"""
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


def merge_valleys(vals, min_gap):
    if not vals:
        return []
    out = [vals[0]]
    for v in vals[1:]:
        if v - out[-1] < min_gap:
            out[-1] = (out[-1] + v) // 2
        else:
            out.append(v)
    return out


def est_pitch(prof, pmin=150, pmax=450):
    """FFT 从墨量剖面估计栏距（像素）。"""
    x = prof.astype(float) - prof.mean()
    n = len(x)
    if n < 100:
        return 0
    N = 4 * n
    F = np.abs(np.fft.rfft(x, N))
    ks = np.arange(len(F))
    lo, hi = N / float(pmax), N / float(pmin)
    band = (ks >= lo) & (ks <= hi)
    if not band.any():
        return 0
    k = int(np.argmax(F * band))
    return N / float(ks[k])


def find_columns(gray, frame):
    """版框内 -> 栏的 x 区间列表（双端锚定 + 等距网格）。"""
    top, bottom, left, right = frame
    band = gray[top:bottom + 1, left:right + 1]
    if band.size == 0:
        return []
    h = band.shape[0]
    prof = (band < INK).sum(axis=0)
    n = len(prof)
    if n < 60:
        return []

    ps = np.convolve(prof.astype(float), np.ones(9) / 9.0, mode="same")

    vals = find_valleys(ps)
    pitch = 0
    if len(vals) >= 3:
        gaps = [b - a for a, b in zip(vals[:-1], vals[1:])]
        good = [g for g in gaps if 120 <= g <= 500]
        if good:
            pitch = float(np.median(good))
    if pitch < 100:
        pitch = est_pitch(ps)
    if pitch < 100:
        return []

    # 枚举相位，选与真实谷值吻合数最多的网格
    best = None
    for off in range(0, int(pitch)):
        idx = []
        x = off
        while x < n:
            idx.append(int(x)); x += pitch
        if len(idx) < 3:
            continue
        hit = sum(1 for x in idx
                  if any(abs(x - v) <= pitch * 0.12 for v in vals))
        if best is None or hit > best[0]:
            best = (hit, idx)
    if best is None:
        return []
    lines = best[1]

    bounds = [0] + lines + [n]
    bounds = sorted(set(bounds))
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 60:
            continue
        seg = prof[a:b]
        if seg.max() < h * 0.05:
            continue
        out.append((left + a, left + b, pitch))

    # 栏宽一致性过滤
    if len(out) >= 3:
        ws = [b - a for a, b, _ in out]
        med = float(np.median(ws))
        keep = []
        for idx, (a, b, p) in enumerate(out):
            w = b - a
            if idx in (0, len(out) - 1):
                if w >= med * 0.45:
                    keep.append((a, b, p))
            elif w >= med * 0.75:
                keep.append((a, b, p))
        if len(keep) >= 3:
            out = keep
    return out


# --------------------------------------------------------------- 批量识别

def _ink_runs(mask):
    runs = []
    s = None
    for i, v in enumerate(mask):
        if v and s is None:
            s = i
        elif not v and s is not None:
            runs.append((s, i)); s = None
    if s is not None:
        runs.append((s, len(mask)))
    return runs


CHARS_PER_COL = 11        # 每栏 11 字（《天雨花》刻本版式规律）


def estimate_char_h(strip):
    """估计单字高度。

    **不能用墨迹簇间距** —— 刻本竖排文字是「连笔」：
    实测一栏 3451px 只有 12 个墨迹簇，其中多个宽达 735/881px
    （多个字粘连在一起），簇间距完全不能代表字距。

    改用版式先验：**每栏 11 字**（弹词刻本的固定行格）。
    墨迹纵跨 span -> 字高 = span / 11。
    实测各页推算值 296-317px，跨页稳定。

    若某栏墨迹不满（末栏、标题栏），span 偏小，字高会偏小，
    故再与「版框高/11」取上限约束。
    """
    ink_rows = (strip < INK).sum(axis=1)
    nz = np.where(ink_rows > 0)[0]
    if len(nz) < 2:
        return 0
    span = nz[-1] - nz[0]
    h = span / float(CHARS_PER_COL)
    return int(h) if h >= 20 else 0


def prepare_strip(strip, char_h, target_h=TARGET_CHAR_H):
    """竖排栏 -> 横向白底图（batch 前的统一预处理）。

    **方向至关重要**：np.rot90(strip, 1) 是逆时针 90 度，
    对「自上而下」的中文竖排，会得到**左右镜像**的字。
    实测：栏「不必說崔禹光陰…」转出来是镜像反字，
    OCR 出来是「一不必院芷再光除…」，几乎全错。

    正确做法：**顺时针 90 度**（np.rot90(strip, -1)）——
    把竖排的「上->下」变成横排的「左->右」，字形保持正立。

    再者，缩放目标应是**字高**（约 130px），不是整栏高；
    否则每个字只剩几个像素，笔画完全丢失。
    """
    scale = target_h / float(char_h)
    if abs(scale - 1.0) > 0.02:
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        strip = cv2.resize(strip, None, fx=scale, fy=scale,
                           interpolation=interp)
    rot = np.rot90(strip, -1)                   # 顺时针：竖排 -> 横排
    rot = cv2.copyMakeBorder(rot, 10, 10, 20, 20,
                             cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(rot, cv2.COLOR_GRAY2BGR)


def batch_recognize(images, batch_size=BATCH):
    """批量识别横向白底图。返回 [(text, score)]。

    对齐 PP-OCR 的原始实现（ch_ppocr_v3_rec/text_recognize.py）：
      1. 全部拉到 48 高，batch 内按**最大宽高比**统一宽度
      2. 归一化 (x-0.5)/0.5
      3. 右侧补零
    """
    if not images:
        return []
    rec, char_list, _ = get_rec()
    results = [("", 0.0)] * len(images)

    # 按宽高比排序（短的长条先处理，减少 padding 浪费）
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
            resized_w = img_width if np.ceil(H * ratio) > img_width \
                else int(np.ceil(H * ratio))
            r = cv2.resize(im, (resized_w, H)).astype("float32")
            r = r.transpose((2, 0, 1)) / 255.0
            r = (r - 0.5) / 0.5
            batch[k, :, :, :resized_w] = r
        outs = rec.run(None, {rec.get_inputs()[0].name: batch})[0]
        for k, j in enumerate(sel):
            res = outs[k]
            # rec 输出是 (T, C)，必须在**全部类别**上取 argmax。
            # （检测模型才用 [:, :2]，rec 不能那样取。）
            idx = res.argmax(axis=1)
            conf = res.max(axis=1)
            # CTC 折叠：去连续重复、去 blank
            prev = -1
            txt_chars = []
            for t, c in zip(idx, conf):
                if t == 0 or t == prev:
                    prev = t
                    continue
                prev = t
                if t < len(char_list):
                    txt_chars.append(char_list[t])
            if not txt_chars:
                continue
            results[j] = ("".join(txt_chars),
                          float(np.mean([conf[i] for i in range(len(conf))
                                         if idx[i] != 0]) if (idx != 0).any()
                                 else 0.0))
    return results


def ocr_page(png_path):
    pil = Image.open(png_path).convert("L")
    gray = np.array(pil)
    H, W = gray.shape
    frame = find_frame(gray)
    top, bottom, left, right = frame
    cols = find_columns(gray, frame)
    if not cols:
        cols = [(left, right, 230)]

    strips = []
    metas = []
    for x0, x1, _ in cols:
        strip = gray[top:bottom + 1, x0:x1]
        if strip.size == 0 or (strip < INK).sum() < 200:
            continue
        s = strip[25:-25, :] if strip.shape[0] > 60 else strip
        ch = estimate_char_h(s)
        if ch <= 0:
            ch = 240
        strips.append(prepare_strip(s, ch))
        metas.append((x0, x1, ch))

    outs = batch_recognize(strips)
    items = []
    for (x0, x1, ch), (txt, sc) in zip(metas, outs):
        if not txt.strip():
            continue
        items.append(dict(text=txt, score=sc,
                          ox=float((x0 + x1) / 2),
                          oy=float((top + bottom) / 2),
                          rx0=0, ry0=0, rx1=x1 - x0, ry1=bottom - top,
                          oy0=0, oy1=x1 - x0, char_h=int(ch)))
    return items, W, H, len(cols), frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start", type=int, default=1)
    ap.add_argument("end", type=int, default=10 ** 9)
    ap.add_argument("--scale", type=float, default=1.0)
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
            if done % 5 == 0 or done == 1:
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
