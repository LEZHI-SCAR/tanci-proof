# -*- coding: utf-8 -*-
"""诊断 v9c 的级联窗口：复算每册 (v_lo, v_hi) 尺寸，找出分配爆炸的册。

不分配大矩阵，只算窗口。
"""
import os, sys, json, re, collections
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import numpy as np
from lhm_align_dp import load_rows, prior_curve
from lhm_align_dp9 import sanitize_anchors_v9

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PAD = 1200
SLOPE = 1.25

anchors = json.load(open(os.path.join(BASE, "work/lhm_align_page/vol_anchor3.json"),
                         encoding="utf-8"))
vols = []
for f, info in anchors.items():
    if "附册" in f:
        continue
    vols.append((info.get("r0", -1), info.get("r1", -1), f, info))
vols.sort()
cleaned, astats = sanitize_anchors_v9(vols, 4.0)

v_floor = 0
rows_out = []
for vi, (r0, r1, f, info) in enumerate(cleaned):
    Nr = r1 - r0
    pv0, pv1 = prior_curve(cleaned, r0, r1, SLOPE)
    span_prior = max(Nr, int(round(pv1 - pv0)))
    slope_est = span_prior / float(Nr)
    need = int(round(Nr * slope_est)) + PAD
    v_lo_prior = int(round(pv0)) - PAD
    v_lo = max(v_lo_prior, v_floor)
    v_lo = min(v_lo, v_lo_prior + PAD * 2)
    v_hi = min(999999, v_lo + need)
    v_hi = max(v_hi, int(round(pv1)) + PAD)
    if v_hi - v_lo < Nr:
        v_hi = v_lo + Nr
    # 模拟 trust（用近似：窗口内 98% 命中，trust ≈ v_lo + 0.97*窗口跨度）
    width = v_hi - v_lo
    trust = v_lo + int(width * 0.97)
    v_floor = max(v_floor, trust + 1)
    rows_out.append((vi + 1, f[:22], Nr, v_lo, v_hi, width, need, round(pv0), round(pv1)))

print("%-4s %-24s %7s %9s %9s %9s %8s %9s %9s" %
      ("册", "文件", "行数", "v_lo", "v_hi", "窗口宽", "need", "pv0", "pv1"))
big = sorted(rows_out, key=lambda x: -x[5])[:15]
for r in big:
    print("%-4d %-24s %7d %9d %9d %9d %8d %9d %9d  <<<" % r)
print()
print("窗口宽 top20 之外的正常值示例：")
for r in rows_out[:3]:
    print("%-4d %-24s %7d %9d %9d %9d %8d %9d %9d" % r)
print()
# 相邻册窗口重叠度
ov = 0
for i in range(1, len(rows_out)):
    if rows_out[i][3] < rows_out[i-1][4]:
        ov += 1
print("相邻册窗口重叠：%d / %d" % (ov, len(rows_out) - 1))
# 窗口宽与行数比
r_ratio = [(r[0], r[1][:20], r[5] / max(1, r[2])) for r in rows_out if r[5] / max(1, r[2]) > 4]
print("窗口宽/行数 > 4 的册：%d" % len(r_ratio))
for x in r_ratio[:10]:
    print("   ", x)
