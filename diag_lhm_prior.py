# -*- coding: utf-8 -*-
"""量化册级先验曲线的精度，评估「带状掩码」是否可行。

思路：每个册级锚点给出 (row, v)。用**相邻册锚点线性插值**去预测该册 r1 处的
韵句位置，与该册真值比较；残差分布决定掩码带宽 band。

同时统计：
  * 锚点残差（相对全局直线）
  * 册内实际 dv/drow 斜率分布
"""
import os
import re
import sys
import json
import collections

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")

anchors = json.load(open(os.path.join(OUTDIR, "vol_anchor3.json"), encoding="utf-8"))
items = []
for f, info in anchors.items():
    if "附册" in f:
        continue
    n = int(re.match(r"^(\d+)_", f).group(1))
    items.append((n, info.get("r0", -1), info.get("r1", -1), info.get("row", -1),
                  info.get("v", -1), info.get("score", 0.0), f))
items.sort()
print("册级锚点 %d 个" % len(items))

rows_ = np.array([it[3] for it in items], dtype=np.float64)
vs_ = np.array([it[4] for it in items], dtype=np.float64)
nums = np.array([it[0] for it in items], dtype=np.float64)

# ---- 1. 全局直线拟合与残差 ----
A = np.vstack([np.ones(len(nums)), nums]).T
coef, *_ = np.linalg.lstsq(A, vs_, rcond=None)
resid = vs_ - (coef[0] + coef[1] * nums)
print("\n全局直线: v = %.1f + %.3f * 册号" % (coef[0], coef[1]))
print("残差: 中位 %.0f  MAD*1.4826 %.0f  max %.0f  min %.0f"
      % (np.median(resid), np.median(np.abs(resid - np.median(resid))) * 1.4826,
         resid.max(), resid.min()))
bad = np.abs(resid) > 4000
print("残差 >4000 的册: %d 个 -> %s" % (bad.sum(),
      ", ".join("册%d(V%d,票%.1f)" % (items[i][0], items[i][4], items[i][5])
                for i in np.where(bad)[0])))
low = np.array([it[5] for it in items]) < 8
print("投票分 <8 的册: %d 个 -> %s" % (low.sum(),
      ", ".join("册%d(V%d,票%.1f)" % (items[i][0], items[i][4], items[i][5])
                for i in np.where(low)[0])))

# ---- 2. 邻册插值在册内的精度：预测 r1 处的 v ----
errs_r1, errs_mid = [], []
for i in range(len(items)):
    n, r0, r1, row, v, sc, f = items[i]
    if i == 0 or i == len(items) - 1:
        continue
    if r1 < 0:
        continue
    # 用前一个锚点 (row_{i-1}, v_{i-1}) 与当前锚点 (row_i, v_i) 线性插值到 r1
    pr, pv = items[i - 1][3], items[i - 1][4]
    if r1 <= pr:
        continue
    pred = pv + (v - pv) * (r1 - pr) / (row - pr)
    errs_r1.append(pred - v)
    mid = (r0 + r1) // 2
    errs_mid.append(pv + (v - pv) * (mid - pr) / (row - pr) - v)
errs_r1 = np.array(errs_r1)
errs_mid = np.array(errs_mid)
print("\n邻册插值外推到册末 r1 的误差: 中位 %.0f  p10 %.0f  p90 %.0f  max %.0f"
      % (np.median(errs_r1), np.percentile(errs_r1, 10),
         np.percentile(errs_r1, 90), np.abs(errs_r1).max()))
print("册中点误差: 中位 %.0f  p10 %.0f  p90 %.0f  max %.0f"
      % (np.median(errs_mid), np.percentile(errs_mid, 10),
         np.percentile(errs_mid, 90), np.abs(errs_mid).max()))

# ---- 3. 册内斜率 dv/drow（相邻锚点之间）----
sl = (vs_[1:] - vs_[:-1]) / np.maximum(rows_[1:] - rows_[:-1], 1)
print("\n相邻锚点间 dv/drow: 中位 %.4f  p10 %.4f  p90 %.4f  min %.3f  max %.3f"
      % (np.median(sl), np.percentile(sl, 10), np.percentile(sl, 90),
         sl.min(), sl.max()))

# ---- 4. 每册行数与对应韵句跨度 ----
nr = np.array([it[2] - it[1] for it in items], dtype=np.float64)
print("\n每册行数: 中位 %.0f  min %.0f  max %.0f" % (np.median(nr), nr.min(), nr.max()))
print("总行 %d，总韵句跨度 %d，比值 %.4f" % (nr.sum(), vs_[-1] - vs_[0],
      (vs_[-1] - vs_[0]) / nr.sum()))
