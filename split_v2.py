# -*- coding: utf-8 -*-
"""几何断句 v2：用**相对间隙**（gap / pitch）替代绝对像素阈值。

诊断依据（diag_gap.py 实测 40 栏 968 个间隙）：
    归一化间隙双峰极其干净：
        P50=0.09  P75=0.13  P85=0.29  P90=0.87  P95=0.97  P99=1.08
    —— 字内间隙 <0.15*pitch，句间间隙 >=0.87*pitch，分界在 0.5 附近。

绝对阈值（现用 GEO_THRESH=20px）的三个问题：
    1. 图像尺度不同则等效 pitch 不同（本次 OCR 渲染与历史批次倍率不一致）
    2. 阈值落在两峰之间的"平坦区"，微小抖动即造成过切/漏切
    3. 过切 -> 碎片单元（1-3字占 33%）-> 流水线在每个碎片强制加标点
       -> 逗号率被推高到 80.9%（参照《再生缘》基准 56.7%）

本模块提供两种切法：
    split_units_rel   相对阈值（默认）
    split_units_auto  每栏自适应（Otsu 双峰 + 相对阈值兜底）
"""
import os, sys
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import numpy as np

# 归一化间隙的分界
GAP_SENT = 0.45        # >= 此值视为句间
GAP_HARD = 0.80        # >= 此值视为「硬断句」（原书句读留白）


def ink_runs(prof):
    runs = []
    inrun = False
    for i, v in enumerate(prof):
        if v > 0 and not inrun:
            s = i; inrun = True
        elif v == 0 and inrun:
            runs.append((s, i)); inrun = False
    if inrun:
        runs.append((s, len(prof)))
    return runs


def _profile(strip):
    if strip.shape[1] >= strip.shape[0]:
        return (strip < 150).sum(axis=0)
    return (strip < 150).sum(axis=1)


def split_units_rel(strip, text, gap_sent=GAP_SENT, dp_align=True):
    """按相对间隙切分，字符按 pitch 对齐回各段。

    返回 [(文本, 字数)]。
    """
    prof = _profile(strip)
    runs = ink_runs(prof)
    chars = [c for c in text if not c.isspace()]
    n = len(chars)
    if n == 0:
        return []
    if len(runs) < 2:
        return [(text, len(text))]

    total_w = runs[-1][1] - runs[0][0]
    pitch = total_w / n

    # 每个 run 的字符区间（按 pitch 均分，DP 优化可选）
    gaps = []
    for i in range(len(runs) - 1):
        g = runs[i + 1][0] - runs[i][1]
        gaps.append((g / pitch, i))       # (归一化间隙, 间隙序号)

    # 句界位置：间隙足够大
    cuts = []
    for gn, gi in gaps:
        if gn >= gap_sent:
            # 把间隙中心映射到字符下标
            mid = (runs[gi][1] + runs[gi + 1][0]) / 2.0
            idx = int(round((mid - runs[0][0]) / pitch))
            cuts.append(idx)
    cuts = sorted(set(c for c in cuts if 1 <= c <= n - 1))

    # 合并过近的切点（避免 1 字碎片）
    merged = []
    for c in cuts:
        if merged and c - merged[-1] < 3:
            merged[-1] = c        # 取后者，保留更多内容在前段
        else:
            merged.append(c)

    if not merged:
        return [(text, n)]

    bounds = [0] + merged + [n]
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b <= a:
            continue
        t = "".join(chars[a:b])
        if t:
            out.append((t, len(t)))
    return out


def split_units_auto(strip, text, gap_sent=GAP_SENT):
    """自适应：先用 Otsu 在本栏间隙上找分界，再用相对阈值兜底。"""
    prof = _profile(strip)
    runs = ink_runs(prof)
    chars = [c for c in text if not c.isspace()]
    n = len(chars)
    if n == 0:
        return []
    if len(runs) < 2:
        return [(text, len(text))]
    total_w = runs[-1][1] - runs[0][0]
    pitch = total_w / n
    gn = np.array([(runs[i+1][0]-runs[i][1]) / pitch for i in range(len(runs)-1)],
                  dtype=float)
    gn = gn[gn > 0]
    thr = gap_sent
    if len(gn) >= 8:
        # Otsu
        hist, edges = np.histogram(gn, bins=24, range=(0, 2.0))
        centers = (edges[:-1] + edges[1:]) / 2
        w = hist.astype(np.float64); tot = w.sum()
        if tot > 0:
            cs = np.cumsum(w); cm = np.cumsum(w * centers)
            mT = cm[-1]
            den = cs * (tot - cs)
            with np.errstate(divide="ignore", invalid="ignore"):
                sig = np.where(den > 0, (mT * cs / tot - cm) ** 2 / den, 0.0)
            k = int(np.argmax(sig))
            cand = float(centers[k])
            if 0.25 <= cand <= 1.2:
                thr = cand
    return split_units_rel(strip, text, gap_sent=thr)


if __name__ == "__main__":
    # 自检：模拟竖栏（文字沿高度方向），3 段墨块 + 大间隙
    # 注意：strip < 150 判的是**暗像素**为墨，故背景取 255（白），墨取 0（黑）
    fake = np.full((100, 20), 255, dtype=np.uint8)
    fake[2:14, 2:18] = 0        # 段1
    fake[24:36, 2:18] = 0       # 段2
    fake[46:58, 2:18] = 0       # 段3
    r = split_units_rel(fake, "abcdefghijkl")
    print("自检 (3段12字):", r)
    assert len(r) == 3, "应切成 3 段"
    assert sum(len(t) for t, _ in r) == 12
    print("OK")
