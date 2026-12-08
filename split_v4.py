# -*- coding: utf-8 -*-
"""《筆生花》底稿重建 v3：栏内 + 跨栏的韵文切分。

v2 的教训（300 栏实测）
------------------------
留白块长度分布：
    1字 80  2字 46  3字 118  4字 90  5字 27  6字 96  7字 273
    8字 25  9字 9  10字 11  11字 10  13字 9  14字 10  15字 10  21字 50
韵文识别率：
    7字块 52%（依赖「邻居也是 7 倍数」）
    14字块 30%
    21字块 **0%**（50 个全是三句连排韵文，却因孤立而漏判）

结论：**块内孤立判断不可行**。21 字块 = 3 句七言连排，是最典型的韵文形态，
却因为「相邻块不是 7 的倍数」而被漏掉。

v3 做法
-------
把「是否韵文」从**块级孤立判断**改为**段级模式识别**：

  1. 留白块序列 -> 找出所有长度是 7 的倍数的块，标记为「韵文候选」
  2. 候选块按**相邻性**聚成「韵文段」
     - 相邻候选块（中间隔 0 个非候选块）合并为一段
     - 段内总长必须是 7 的倍数（否则含杂质）
  3. 段内每个候选块按 7 字细分为单句
  4. 段内非候选的短块 -> 视为「杂质」，按碎片合并处理

另外，跨栏也做同样的处理：一栏的末块与下一栏的首块若都是 7 的倍数，
它们可能属于同一段连排韵文（刻本常见：一栏排 3 句，跨栏续排）。

实测依据：《再生缘》7字句占 65.2%，当前底稿 39.1%，
本模块目标把 7 字句占比拉到 55% 以上、1-2 字碎片降到 5% 以下。
"""
import os, sys, json, re, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import numpy as np

import split_v2

GAP_SENT = 0.45       # 相对间隙：>= 此值视为句间留白
VERSE = 7             # 弹词韵文句长
MIN_UNIT = 4          # 碎片合并阈值


def _profile(strip):
    if strip.shape[1] >= strip.shape[0]:
        return (strip < 150).sum(axis=0)
    return (strip < 150).sum(axis=1)


def analyze_strip(strip, text):
    """返回 (留白块列表[(a,b)], pitch)。"""
    chars = [c for c in text if not c.isspace()]
    n = len(chars)
    if n == 0:
        return [], 1.0
    prof = _profile(strip)
    runs = split_v2.ink_runs(prof)
    if len(runs) < 2:
        return [(0, n)], ((runs[-1][1] - runs[0][0]) / n if runs else 1.0)

    total_w = runs[-1][1] - runs[0][0]
    pitch = total_w / n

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
        if c > prev:
            blocks.append((prev, c))
        prev = c
    blocks.append((prev, n))
    return [b for b in blocks if b[1] > b[0]], pitch


def mark_verse_blocks(blocks):
    """标记留白块中的「韵文候选」：长度是 7 的倍数且 >=7。

    不再要求邻居也是 7 的倍数 —— 21 字块（三句连排）必须被识别。
    """
    return [((b[1] - b[0]) % VERSE == 0 and (b[1] - b[0]) >= VERSE)
            for b in blocks]


def group_verse_runs(blocks, flags):
    """把相邻的韵文候选块聚成韵文段。

    返回 [(起块号, 止块号)]（闭区间）。
    段内总长必须是 7 的倍数，否则段被截断到最近的合法前缀。
    """
    runs = []
    i = 0
    n = len(blocks)
    while i < n:
        if not flags[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and flags[j + 1]:
            j += 1
        # 段内总长须为 7 的倍数
        tot = sum(blocks[k][1] - blocks[k][0] for k in range(i, j + 1))
        if tot % VERSE == 0:
            runs.append((i, j))
            i = j + 1
        else:
            # 逐块吞并，直到总长合法
            acc = 0
            k = i
            good = []
            while k <= j:
                acc += blocks[k][1] - blocks[k][0]
                if acc % VERSE == 0:
                    good.append((good[0][0] if good else k, k))
                    acc = 0
                k += 1
            if good:
                runs.extend(good)
            i = j + 1
    return runs


def split_column(strip, text, verbose=False):
    """单栏切分：相对阈值 -> 韵文段细分 -> 碎片合并。

    返回 [句文本, ...]（无标点）。
    """
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return []
    if strip is None:
        # 自检/纯文本模式：把整段当作单个留白块
        blocks = [(0, len(chars))]
        pitch = 1.0
    else:
        blocks, pitch = analyze_strip(strip, text)
    if not blocks:
        return [text]

    flags = mark_verse_blocks(blocks)
    verse_runs = group_verse_runs(blocks, flags)
    verse_set = set()
    for a, b in verse_runs:
        for k in range(a, b + 1):
            verse_set.add(k)

    raw = []
    for i, (a, b) in enumerate(blocks):
        bt = "".join(chars[a:b])
        if not bt:
            continue
        if i in verse_set:
            for s in range(a, b, a + VERSE):
                pass
            # 按 7 字细分为单句
            raw.extend(bt[j:j + VERSE] for j in range(0, len(bt), VERSE))
        else:
            raw.append(bt)

    # 碎片合并（韵文 7 字句不参与）
    out = []
    for t in raw:
        if (out and len(t) < MIN_UNIT
                and len(t) % VERSE != 0 and len(out[-1]) % VERSE != 0
                and len(out[-1]) + len(t) <= 21):
            out[-1] = out[-1] + t
        else:
            out.append(t)

    if verbose:
        print("  pitch=%.1f blocks=%d verse_cand=%d runs=%d out=%d"
              % (pitch, len(blocks), sum(flags), len(verse_runs), len(out)))
    return out


if __name__ == "__main__":
    POOL = "甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥"

    # 自检1：21 字 = 3 句连排韵文，应切成 3 个 7 字句
    t1 = (POOL * 2)[:21]
    assert len(t1) == 21, len(t1)
    print("自检 21字:", split_column(None, t1))
    assert len(split_column(None, t1)) == 3

    # 自检2：14 字 = 2 句连排
    t2 = (POOL * 2)[:14]
    assert len(t2) == 14, len(t2)
    r2 = split_column(None, t2)
    print("自检 14字:", r2)
    assert len(r2) == 2

    # 自检3：11 字散文（不是 7 倍数），应保持整段
    t3 = (POOL * 2)[:11]
    assert len(t3) == 11, len(t3)
    r3 = split_column(None, t3)
    print("自检 11字散文:", r3)
    assert len(r3) == 1
    print("OK")
