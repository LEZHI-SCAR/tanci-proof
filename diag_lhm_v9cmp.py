# -*- coding: utf-8 -*-
"""对比 v8 / v8m / v9 三版对齐，找出 v9 相对 v8 的得失。

关注：
  ① 共有命中行的 row2v 是否一致（一致则两版结论等价）
  ② v8 独有命中的分数分布 vs v9 独有命中的分数分布
     （若 v8 独有的分数更低，说明 v8 那部分是误配，v9 剔除是对的）
  ③ v9 低命中册的原因：窗口被级联推后？先验偏差？
"""
import os
import re
import sys
import json
import collections

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_dp import load_rows

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")

d = json.load(open(os.path.join(BASE, "work", "lhm_teng_base3.json"), encoding="utf-8"))
pages = d["pages"]
rows = load_rows(pages)

z8 = np.load(os.path.join(OUTDIR, "line_map8.npz"))
z8m = np.load(os.path.join(OUTDIR, "line_map8m.npz"))
z9 = np.load(os.path.join(OUTDIR, "line_map9.npz"))
r8, c8 = z8["row2v"], z8["vconf"]
r8m = z8m["row2v"]
r9, c9 = z9["row2v"], z9["vconf"]

h8, h9 = r8 >= 0, r9 >= 0
both = h8 & h9
print("=== ① 共有命中行的一致性 ===")
same = (r8[both] == r9[both])
print("  v8 命中 %d，v9 命中 %d，共有 %d" % (h8.sum(), h9.sum(), both.sum()))
print("  共有行中 row2v 相同：%d（%.2f%%），不同 %d"
      % (same.sum(), 100.0 * same.mean(), (~same).sum()))
if (~same).any():
    diff = np.abs(r8[both] - r9[both])
    print("  不同时的偏差: 中位 %.0f  p90 %.0f  max %d"
          % (np.median(diff[~same]), np.percentile(diff[~same], 90), diff[~same].max()))

print("\n=== ② 独有命中的分数分布 ===")
for name, c, mask in (("v8 独有", c8, h8 & ~h9), ("v9 独有", c9, h9 & ~h8)):
    if mask.sum() == 0:
        print("  %s: 0 行" % name)
        continue
    v = c[mask]
    print("  %s: %d 行  分数中位 %.3f  <0.34 占 %.1f%%  <0.5 占 %.1f%%"
          % (name, mask.sum(), np.median(v), 100 * (v < 0.34).mean(), 100 * (v < 0.5).mean()))

print("\n=== ③ v9 低命中册诊断 ===")
rep9 = json.load(open(os.path.join(BASE, "logs", "lhm_align_dp9_report.json"), encoding="utf-8"))
rep8 = json.load(open(os.path.join(BASE, "logs", "lhm_align_dp_report.json"), encoding="utf-8"))
pv9 = {p["f"]: p for p in rep9["per_vol"]}
pv8 = {p["f"]: p for p in rep8["per_vol"]}
print("  %-26s %6s %6s %7s %7s %8s %8s" %
      ("册", "v8行", "v9行", "v8命中", "v9命中", "v8窗口", "v9窗口"))
low = [f for f, p in pv9.items() if p["rows"] > 500 and p["match_rate"] < 0.85]
for f in low[:20]:
    a, b = pv8.get(f), pv9[f]
    if not a:
        continue
    print("  %-26s %6d %6d %7d %7d  V%d..%d V%d..%d"
          % (f[:26], a["rows"], b["rows"], a["matched"], b["matched"],
             a["v_lo"], a["v_hi"], b["v_lo"], b["v_hi"]))
print("  v9 低命中册数: %d（v8: %d）"
      % (len(low), len([f for f, p in pv8.items() if p["rows"] > 500 and p["match_rate"] < 0.85])))

print("\n=== ④ 册级窗口推进连续性（v9）===")
seq = [(p["f"][:26], p["v_lo"], p["v_hi"], p["matched"], p["rows"])
       for p in rep9["per_vol"]]
prev_hi = -1
jump = []
for f, lo, hi, m, n in seq:
    if lo < prev_hi:
        jump.append((f, prev_hi, lo))
    prev_hi = hi
print("  窗口重叠（v_lo < 前册 v_hi）: %d 册" % len(jump))
for f, ph, lo in jump[:10]:
    print("     %-26s 前册 v_hi=%d  本册 v_lo=%d" % (f, ph, lo))
