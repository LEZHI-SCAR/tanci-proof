# -*- coding: utf-8 -*-
"""《天雨花》刻本竖排 OCR：逐字切分 + 逐字识别 + 字形投票。

本模块是《天雨花》**刻本一侧**的 OCR 实现，
与 ocr_tyh_v7 的整栏识别互补。

背景（实测结论）
----------------
1. 刻本竖排、每栏 9-11 字列、栏宽严格等距（223-269px）。
2. **汉字在竖排中本身正立**，整体旋转会把字转倒 —— 这是早期
   识别全面失败的主因（试过 CCW / CW / 翻转四种组合）。
3. rec 模型是**文本行模型**，输入单字会严重退化；
   输入 25 字的长行也会退化（笔画被拉伸）。
   -> 折中：切成 4-6 字的小段，每段保持原比例。
4. 刻本连笔严重，一栏 3451px 只有 12 个墨迹簇，
   簇间距**不能**代表字距。
   -> 用**纵向投影的低墨点**作为字间隙。

本模块的输出是「逐字候选 + 置信度」，供上层做字形投票与对齐。
"""
import os
import config_paths as _cfg
import os, sys, json
import numpy as np
import cv2

BASE = _cfg.BASE
sys.path.insert(0, BASE)

INK = 150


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


def find_char_gaps(strip, min_ink_ratio=0.06, merge_gap=18):
    """在竖排栏内找**字间隙**。

    返回切点列表（像素位置）。切点 = 低墨簇的中心。

    参数
    ----
    min_ink_ratio  判定为「空隙」的墨量上限（相对栏宽）
    merge_gap      相邻空隙点间距小于此值则合并（同一空隙的多段）
    """
    W = strip.shape[1]
    vp = (strip < INK).sum(axis=1)
    lo = np.where(vp < W * min_ink_ratio)[0]
    if len(lo) == 0:
        return []
    groups = []
    for v in lo:
        if groups and v - groups[-1][-1] <= merge_gap:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [int(np.mean(gp)) for gp in groups]


def split_cells(strip, min_h=25, max_h=260):
    """把栏切成字格。返回 [(y0, y1)]。"""
    cuts = find_char_gaps(strip)
    if not cuts:
        return [(0, strip.shape[0])]
    cells = []
    for i in range(len(cuts) - 1):
        a, b = cuts[i], cuts[i + 1]
        if min_h <= b - a <= max_h:
            cells.append((a, b))
    return cells


def crop_glyph(cell):
    """从字格裁出字形（去横向空白）。"""
    hp = (cell < INK).sum(axis=0)
    nz = np.where(hp > 0)[0]
    if len(nz) == 0:
        return None
    return cell[:, nz[0]:nz[-1] + 1]


def to_line_image(glyphs, size=48, gap=8):
    """把若干字格横向拼成一行白底图（每字保持自身比例，居中）。

    这是 rec 模型的原生输入形态：短文本行。
    """
    tiles = []
    for g in glyphs:
        h, w = g.shape
        sc = size / float(h)
        t = cv2.resize(g, (max(6, int(round(w * sc))), size),
                       interpolation=cv2.INTER_AREA)
        canvas = np.full((size + 2 * gap, t.shape[1] + 2 * gap), 255, np.uint8)
        canvas[gap:gap + size, gap:gap + t.shape[1]] = t
        tiles.append(canvas)
    if not tiles:
        return None
    return np.hstack(tiles)


class JieRecognizer(object):
    """刻本栏 -> 逐字结果。复用 ocr_tyh_v7 的批量 rec。"""

    def __init__(self, batch=24):
        import ocr_tyh_v7 as V7
        self.V7 = V7
        self.batch = batch
        self.rec, self.char_list, self.dict = V7.get_rec()

    def recognize_lines(self, images):
        return self.V7.batch_recognize(images, batch_size=self.batch)

    def recognize_column(self, strip, per_line=5):
        """识别一栏，返回 (逐字文本, 逐字置信度列表)。

        per_line：每多少个字拼成一条送 rec（4-6 较稳）
        """
        cells = split_cells(strip)
        glyphs = []
        for (a, b) in cells:
            g = crop_glyph(strip[a:b, :])
            if g is None or g.shape[0] < 12 or g.shape[1] < 8:
                continue
            glyphs.append(g)
        if not glyphs:
            return "", []

        imgs = []
        groups = []
        for i in range(0, len(glyphs), per_line):
            grp = glyphs[i:i + per_line]
            im = to_line_image(grp)
            if im is None:
                continue
            im = cv2.copyMakeBorder(im, 10, 10, 14, 14,
                                    cv2.BORDER_CONSTANT, value=255)
            imgs.append(cv2.cvtColor(im, cv2.COLOR_GRAY2BGR))
            groups.append((len(grp), len(imgs) - 1))

        res = self.recognize_lines(imgs)
        chars, scores = [], []
        for n, gi in groups:
            text, sc = res[gi]
            cs = list(text)
            for j in range(n):
                if j < len(cs):
                    chars.append(cs[j])
                    scores.append(sc)
                else:
                    chars.append("?")
                    scores.append(0.0)
        return "".join(chars), scores
