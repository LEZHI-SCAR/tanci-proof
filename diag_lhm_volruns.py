# -*- coding: utf-8 -*-
"""诊断（v5）：owner_vol 游程长度分布 —— 决定册首标记的插入策略。

问题
----
内容序（韵句号升序）下，owner_vol 会抖动：
  ① **结构性回跳**：誊印 66/67 装订颠倒 ⇒ 65→67→66（各占数千韵句，是真结构）
  ② **对齐渗漏**：个别誊印行匹配到邻册韵句 ⇒ 77→78→77（仅数韵句，是噪声）

策略
----
按游程长度把二者分开：
  - 长游程（≥ 阈值）视为真结构 → 插入册首标记
  - 短游程视为对齐渗漏 → 归并进相邻游程，不插标记
"""
import os
import re
import sys
import json
import collections

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
from lhm_align_line import load_v98_verses
from lhm_align_dp import load_rows

RE_VOLNUM = re.compile(r"^(\d{1,3})_")
THRESH = 50

verses = load_v98_verses(verbose=True)
n_v = len(verses)
d = json.load(open(os.path.join(BASE, "work", "lhm_teng_base3.json"), encoding="utf-8"))
pages = d["pages"]
rows = load_rows(pages)
rowidx = {}
for i, (h, pi, li) in enumerate(rows):
    rowidx[(pi, li)] = i
M = len(rows)

z = np.load(os.path.join(BASE, "work", "lhm_align_page", "line_map12mr.npz"))
row2v, v2row = z["row2v"], z["v2row"]

vol_of_row = np.full(M, -1, dtype=np.int32)
vol_name = {}
for pi, pg in enumerate(pages):
    if pg.get("aux"):
        continue
    m = RE_VOLNUM.match(pg["f"])
    if not m:
        continue
    vn = int(m.group(1))
    vol_name.setdefault(vn, pg["f"].replace("_RapidOCRver_", "").replace(".txt", ""))
    for li, (t, k) in enumerate(zip(pg["u"], pg["k"])):
        if k != "t":
            continue
        ri = rowidx.get((pi, li))
        if ri is not None:
            vol_of_row[ri] = vn

owner = np.full(n_v, -1, dtype=np.int32)
for v in range(n_v):
    ri = int(v2row[v])
    if ri >= 0 and ri < M:
        owner[v] = vol_of_row[ri]

# ---- 游程（未认领韵句 owner=-1 视为「沿用当前册」，不切游程） ----
runs = []
cur, start = None, 0
for v in range(n_v):
    o = int(owner[v])
    if o < 0:
        continue                      # 未认领：不切段
    if o != cur:
        if cur is not None:
            runs.append((start, v - 1, cur))
        cur, start = o, v
if cur is not None:
    runs.append((start, n_v - 1, cur))

lens = collections.Counter()
short_runs = []
for a, b, vn in runs:
    L = b - a + 1
    if vn < 0:
        continue
    lens[min(L, 100000)] += 1
    if L < THRESH:
        short_runs.append((a, b, vn, L))

print("=== 游程长度分布（<%d 的游程单列）===" % THRESH)
for L in sorted(lens):
    if L < THRESH:
        continue
    print("   长度 %6d 的游程 %5d 个" % (L, lens[L]))
print("   长度 <%d 的游程 %5d 个（合计 %d 韵句）"
      % (THRESH, len(short_runs), sum(r[3] for r in short_runs)))

print("\n=== 短游程（前 30 条）===")
for a, b, vn, L in short_runs[:30]:
    print("   V%-8d..%-8d  册%03d  长 %d" % (a, b, vn, L))

print("\n=== 短游程涉及的册号 ===")
print("   %s" % collections.Counter(r[2] for r in short_runs).most_common(20))

print("\n=== 长游程中的册序回跳（真结构）===")
long_runs = [(a, b, vn) for a, b, vn in runs if vn >= 0 and (b - a + 1) >= THRESH]
prev = None
for a, b, vn in long_runs:
    if prev is not None and vn < prev:
        print("   册%03d → 册%03d   (V%d..%d，长 %d)"
              % (prev, vn, a, b, b - a + 1))
    prev = vn

print("\n=== 长游程总数 = %d ===" % len(long_runs))
for a, b, vn in long_runs[:3] + long_runs[-3:]:
    print("   V%-8d..%-8d  册%03d" % (a, b, vn))
