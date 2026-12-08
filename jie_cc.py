# -*- coding: utf-8 -*-
"""《天雨花》刻本：大字稀疏页（如诗词、序跋）的切栏。

正文密排页（每栏 13-15 字）：用等距网格 + 谷对齐（find_columns 已验证）。
大字稀疏页（每栏 4-8 字）：字与字之间空隙大，
用**连通域 x 聚类**切栏才准。
"""
import os, sys
import numpy as np
import cv2
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jie_grid as JG


def strip_frame_lines(g, top, bottom, left, right):
    """清掉版框线与贯穿竖线，避免它们把整页连成一片。

    刻本/石印本页面上有多条**贯穿整个版框高度的竖线**：
    左右版框线、中缝线、界栏线。它们会让水平投影的每一行都有墨，
    导致无法按行切分。做法：找出墨量占版框高度 >55% 的列，
    把这些列整列抹白。
    """
    out = g.copy()
    band = out[top:bottom + 1, :]
    H = band.shape[0]
    ink = band < JG.INK
    colink = ink.sum(axis=0)
    vlines = [i for i in range(band.shape[1]) if colink[i] > H * 0.55]
    # 分组（连续列）
    grp = []
    s = None
    prev = -9
    for i in vlines:
        if i - prev <= 6:
            if s is None:
                s = i
        else:
            if s is not None:
                grp.append((s, prev))
            s = i
        prev = i
    if s is not None:
        grp.append((s, prev))
    for a, b in grp:
        for x in range(max(0, a - 4), min(out.shape[1], b + 5)):
            out[top:bottom + 1, x] = 255
    return out, grp


def cc_columns(g, top, bottom, left, right, min_width=40):
    """连通域 x 聚类切栏。

    1) 清掉版框线
    2) 二值化 + **水平分行**
    3) 逐行内按 x 间隙聚类
    4) 合并各行得到的栏（按 x 区间众数）
    """
    band, vgrp = strip_frame_lines(g, top, bottom, left, right)
    band = band[top:bottom + 1, left:right + 1]
    if band.size == 0:
        return []
    ink = (band < JG.INK).astype(np.uint8)
    H, W = ink.shape
    # ---- 水平分行
    rows = ink.sum(axis=1)
    occupied = rows > 0
    runs = []
    s = None
    for i, v in enumerate(occupied):
        if v and s is None:
            s = i
        elif not v and s is not None:
            runs.append((s, i - 1))
            s = None
    if s is not None:
        runs.append((s, H - 1))
    lines = []
    for a, b in runs:
        if lines and a - lines[-1][1] <= 3:
            lines[-1] = (lines[-1][0], b)
        else:
            lines.append((a, b))
    # ---- 逐行内按 x 间隙聚类
    colbounds = []
    for a, b in lines:
        if b - a < 6:
            continue
        seg = ink[a:b + 1, :]
        colocc = seg.sum(axis=0) > 0
        xruns = []
        s2 = None
        for i, v in enumerate(colocc):
            if v and s2 is None:
                s2 = i
            elif not v and s2 is not None:
                xruns.append((s2, i - 1))
                s2 = None
        if s2 is not None:
            xruns.append((s2, W - 1))
        for xa, xb in xruns:
            if xb - xa >= 8:
                colbounds.append((xa, xb))
    if not colbounds:
        return []
    # 聚类：按 x 起点排序，间隙 > min_gap 则另立一栏
    colbounds.sort()
    if not colbounds:
        return []
    # 先按行内连续块分组（同一栏的字块是离散的，需靠"栏心"聚合）
    # 用 1D 密度：把 x 轴上被字覆盖的位置标为 1，做闭运算连成"栏带"
    occ2 = np.zeros(W, dtype=np.int32)
    for xa, xb in colbounds:
        occ2[xa:xb + 1] += 1
    # 闭运算：填补宽度 <= close_w 的空隙（同一栏内字的间隙）
    close_w = max(8, int(min_width * 0.9))
    occ3 = occ2.copy()
    idx = 0
    while idx < W:
        if occ3[idx] == 0:
            j = idx
            while j < W and occ3[j] == 0:
                j += 1
            if j - idx <= close_w:
                occ3[idx:j] = 1
            idx = j
        else:
            idx += 1
    # 取出连续带
    bands = []
    s = None
    for i in range(W + 1):
        v = occ3[i] if i < W else 0
        if v and s is None:
            s = i
        elif not v and s is not None:
            bands.append((s, i - 1))
            s = None
    out = []
    for a, b in bands:
        if b - a >= min_width:
            out.append((left + a, left + b))
    return out


if __name__ == "__main__":
    import ocr_tyh_jie_mp as M
    for pg in sys.argv[1:]:
        g = np.array(Image.open("books/tianyuhua_jie/img/s100/%s.png" % pg).convert("L"))
        top, bottom, left, right = M.find_frame(g)
        print("==", pg, "frame", top, bottom, left, right)
        cc = cc_columns(g, top, bottom, left, right)
        print("  cc cols:", len(cc), [(a, b) for a, b in cc][:20])
        grid = M.find_columns(g, (top, bottom, left, right))
        print("  grid cols:", len(grid), [(a, b) for a, b, _ in grid][:20])
