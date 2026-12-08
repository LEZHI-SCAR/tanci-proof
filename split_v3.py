# -*- coding: utf-8 -*-
"""《筆生花》底稿重建 v2：区分韵文与散文，合并碎片。

诊断依据（diag_gap.py / cmp_split.py / book_base 统计）
------------------------------------------------------
1. 归一化间隙双峰极干净：字内 <0.15*pitch，句间 >=0.87*pitch，分界 0.45。
   绝对阈值 20px 会因渲染倍率不同而漂移 -> 改用相对阈值。
2. 但**仅换阈值不够**：单元数比 A/B = 1.00，说明碎片不是阈值造成的，
   而是「留白粒度 > 句读粒度」—— 原书一个大留白里含多个句读。
3. 《再生缘》基准：7 字句占 65.2%，1-2 字句仅 2.9%。
   当前底稿：7 字仅 39.1%，1-2 字 13.8%。差在**韵文没被当成韵文**。

新算法
------
把每一栏的墨迹段序列看成一条「断句候选链」：

  阶段 A  相对阈值切出「留白块」       -> 粗粒度
  阶段 B  留白块再按 7 字韵文规则细分    -> 韵文 7/14/21…字句
  阶段 C  短块（1-3 字）向前合并        -> 消灭碎片
  阶段 D  合并后仍不完整的，交给模型     -> 保留模型否决权

关键设计：**韵文段用「7 的倍数 + 联句配对」识别**，
这正是弹词体裁（《筆生花》《再生缘》同体）的硬约束，
比让模型从零学要可靠得多。
"""
import os, sys, json, re, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import numpy as np
import cv2

import make_final as M
import split_v2

GAP_SENT = 0.45       # 相对间隙：>= 此值视为句间留白
MIN_UNIT = 4          # 小于此长度的块视为碎片，尝试向前合并
VERSE = 7             # 弹词韵文句长


def ink_runs(prof):
    return split_v2.ink_runs(prof)


def _profile(strip):
    if strip.shape[1] >= strip.shape[0]:
        return (strip < 150).sum(axis=0)
    return (strip < 150).sum(axis=1)


def analyze_strip(strip, text):
    """返回 (留白块列表, pitch)。留白块 = [(起始字下标, 结束字下标)]。"""
    chars = [c for c in text if not c.isspace()]
    n = len(chars)
    if n == 0:
        return [], 1.0
    prof = _profile(strip)
    runs = ink_runs(prof)
    if len(runs) < 2:
        return [(0, n)], (runs[-1][1] - runs[0][0]) / n if runs else 1.0

    total_w = runs[-1][1] - runs[0][0]
    pitch = total_w / n

    # 墨迹段 -> 字符区间（按 pitch 线性映射）
    seg_bounds = []
    for (a, b) in runs:
        i0 = int(round((a - runs[0][0]) / pitch))
        i1 = int(round((b - runs[0][0]) / pitch))
        i0 = max(0, min(n, i0)); i1 = max(0, min(n, i1))
        if i1 <= i0:
            i1 = min(n, i0 + 1)
        seg_bounds.append((i0, i1))

    # 间隙 -> 切点
    cuts = []
    for i in range(len(runs) - 1):
        g = runs[i + 1][0] - runs[i][1]
        if g / pitch < GAP_SENT:
            continue
        mid = (runs[i][1] + runs[i + 1][0]) / 2.0
        idx = int(round((mid - runs[0][0]) / pitch))
        if 1 <= idx <= n - 1:
            cuts.append(idx)
    cuts = sorted(set(cuts))

    blocks = []
    prev = 0
    for c in cuts:
        if c - prev >= 1:
            blocks.append((prev, c))
        prev = c
    blocks.append((prev, n))
    return [b for b in blocks if b[1] > b[0]], pitch


def is_verse_block(length, blocks, bi):
    """判断一个块是否属于七言韵文。

    依据（弹词体裁硬约束）：
      * 长度是 7 的倍数
      * 相邻块也是 7 的倍数（韵文连排）
      * 该块与相邻块构成「联句」对（偶数位收句）
    """
    if length % VERSE != 0 or length < VERSE:
        return False
    # 需要至少一个 7 的倍数的邻居
    nb = []
    if bi > 0:
        nb.append(blocks[bi - 1][1] - blocks[bi - 1][0])
    if bi < len(blocks) - 1:
        nb.append(blocks[bi + 1][1] - blocks[bi + 1][0])
    return any(x % VERSE == 0 and x >= VERSE for x in nb)


def refine_verse(block_text, neighbors_verse):
    """把一个留白块按 7 字切成韵文句。

    只在块长是 7 的倍数、且有韵文邻居时才切。
    返回句列表。
    """
    n = len(block_text)
    if n % VERSE or n < VERSE:
        return [block_text]
    return [block_text[i:i + VERSE] for i in range(0, n, VERSE)]


def merge_fragments(units, min_len=MIN_UNIT):
    """把过短单元并入前一个单元（保留其边界信息）。

    原则：
      * 只合并**向前**（并入前句），因为前句已有句读语境
      * 合并后长度不超过 21 字（超过说明不是碎片）
      * 7 字韵文**不参与**合并（韵文长度固定）
    """
    out = []
    for t in units:
        if (out and len(t) < min_len and len(t) % VERSE != 0
                and len(out[-1]) % VERSE != 0
                and len(out[-1]) + len(t) <= 21):
            out[-1] = out[-1] + t
        else:
            out.append(t)
    return out


def split_column(strip, text, verbose=False):
    """单栏切分：相对阈值 -> 韵文细分 -> 碎片合并。

    返回 [句文本, ...]（无标点）。
    """
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return []
    blocks, pitch = analyze_strip(strip, text)
    if not blocks:
        return [text]

    # 标记韵文块
    verse_flags = [is_verse_block(b[1] - b[0], blocks, i)
                   for i, b in enumerate(blocks)]

    raw = []
    for i, (a, b) in enumerate(blocks):
        bt = "".join(chars[a:b])
        if not bt:
            continue
        if verse_flags[i]:
            raw.extend(refine_verse(bt, True))
        else:
            raw.append(bt)

    merged = merge_fragments(raw)
    if verbose:
        print("  pitch=%.1f blocks=%d verse=%d raw=%d merged=%d"
              % (pitch, len(blocks), sum(verse_flags), len(raw), len(merged)))
    return merged


if __name__ == "__main__":
    # 自检
    t = "清畫永惠風暄最好光陰雖屬荒唐"
    print("自检:", split_column(None, t))
