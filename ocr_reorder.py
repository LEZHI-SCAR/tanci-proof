# -*- coding: utf-8 -*-
"""竖排列序的**正确**规则：x 聚类 + 栏内 cy 升序。

背景
----
`ocr_pipeline.py` 里的 reorder() 用 `(-cx, +cy)` 排序。这在扫描端正时
恰好等价于「竖栏右→左、栏内上→下」，但：

  1. 扫描有倾斜，同一竖栏的三段 cx 并不相等
     （页 61 实测：1132 / 1114 / 1111，斜率约 0.013 px/px）；
     严格按 cx 排序会把同一栏的三段**劈开**到不同栏里。
  2. 真正的规则是「先聚类成栏，再按栏内 y 排」。

正确做法
--------
  1. 取每个框的中心 cx；
  2. 把 cx 从大到小排序，按**相邻间隔**切成「栏」（间隔大于阈值即断栏）；
  3. 栏与栏之间按 cx 从大到小（右→左）排列；
  4. 栏内按 cy 从小到大（上→下）排列。

本模块同时提供：
  * `reorder_fixed(boxes)`  —— 返回正确顺序的框；
  * `reorder_old(boxes)`   —— 复现旧版 (-cx,-cy) 行为，用于对照；
  * `reorder_cluster(boxes)` —— 更稳的「栏内 y 升序」变体（按 x 容差聚类）。
"""
import numpy as np


def _cx(b):
    return (b[0][0][0] + b[0][2][0]) / 2.0


def _cy(b):
    return (b[0][0][1] + b[0][2][1]) / 2.0


def _x_tol(boxes):
    """栏聚类容差：取框宽的 0.8 倍与 40px 的较大者。

    框宽 = 一条竖行的字高量级（约 30~50px）；扫描倾斜造成的栏内 cx 偏差
    实测约 20px，0.8 倍框宽足够把同一栏聚到一起，又不至于把相邻栏
    （间距约 120px）并进来。
    """
    ws = []
    for b in boxes:
        p = b[0]
        w = max(abs(p[1][0] - p[0][0]), abs(p[2][0] - p[3][0]))
        if w > 0:
            ws.append(w)
    if not ws:
        return 40.0
    return max(float(np.median(ws)) * 0.8, 40.0)


def reorder_cluster(boxes, tol=None):
    """正确列序：右→左分栏，栏内上→下。"""
    if not boxes:
        return boxes
    if tol is None:
        tol = _x_tol(boxes)
    idx = sorted(range(len(boxes)), key=lambda i: -_cx(boxes[i]))
    groups = []
    cur = [idx[0]]
    curx = _cx(boxes[idx[0]])
    for i in idx[1:]:
        x = _cx(boxes[i])
        if abs(curx - x) <= tol:
            cur.append(i)
            curx = (curx * (len(cur) - 1) + x) / len(cur)
        else:
            groups.append(cur)
            cur = [i]
            curx = x
    groups.append(cur)
    out = []
    for g in groups:
        g.sort(key=lambda i: _cy(boxes[i]))
        out.extend(g)
    return [boxes[i] for i in out]


def reorder_fixed(boxes):
    """严格 (-cx, +cy)：栏内按 y 升序，但不做聚类。
    用于与 reorder_cluster 对照（扫描端正时两者一致）。"""
    if not boxes:
        return boxes
    vertical = 0
    for b in boxes:
        x0, y0 = b[0][0][0], b[0][0][1]
        x2, y2 = b[0][2][0], b[0][2][1]
        if abs(y2 - y0) > abs(x2 - x0):
            vertical += 1
    if vertical > len(boxes) / 2:
        return sorted(boxes, key=lambda b: (-_cx(b), _cy(b)))
    return sorted(boxes, key=lambda b: (_cy(b), _cx(b)))


def reorder_old(boxes):
    """复现旧版：竖排 (-cx, -cy)。—— 榴花梦现存 txt 即由此产生。"""
    if not boxes:
        return boxes
    vertical = 0
    for b in boxes:
        x0, y0 = b[0][0][0], b[0][0][1]
        x2, y2 = b[0][2][0], b[0][2][1]
        if abs(y2 - y0) > abs(x2 - x0):
            vertical += 1
    if vertical > len(boxes) / 2:
        return sorted(boxes, key=lambda b: (-_cx(b), -_cy(b)))
    return sorted(boxes, key=lambda b: (_cy(b), _cx(b)))
