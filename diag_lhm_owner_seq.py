# -*- coding: utf-8 -*-
"""诊断：正文按**内容顺序（韵句号升序）**重建后，册头插入序列是否跳变。

背景
----
影印誊印本第66冊与第67冊**装订错序**，第77冊**册内倒序**。
旧版正文按「页 → 行」物理序输出，韵句号会倒退 ⇒ 韵句重复输出、底本文字写错。
新版按韵句号升序输出，但册头（【卷XX】）由 owner[v] 决定 ——
若 owner 序列在册66/67 处出现 **65→67→66→68** 的跳变，
正文里的册号标注就会**乱序**，读起来别扭，必须处理。

本脚本输出
  1. owner 序列的「区段」划分（每段 = 连续同一册）
  2. 所有非单调（回跳）区段的详情
  3. 册77 倒序册的 owner 归属是否仍然正确
"""
import os
import sys
import json
import collections

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
from lhm_align_line import load_v98_verses
from lhm_align_dp import load_rows

ALIGN = os.path.join(BASE, "work", "lhm_align_page", "line_map12mr.npz")
BASEJSON = os.path.join(BASE, "work", "lhm_teng_base3.json")

print("加载 1998 韵句 ...", flush=True)
verses = load_v98_verses(verbose=True)
n_v = len(verses)

d = json.load(open(BASEJSON, encoding="utf-8"))
pages = d["pages"]
rows = load_rows(pages)
rowidx = {}
for i, (h, pi, li) in enumerate(rows):
    rowidx[(pi, li)] = i
M = len(rows)

z = np.load(ALIGN)
row2v = z["row2v"]
v2row = z["v2row"]

# ---- 行 → 册 ----
vol_files = []
vol_of_row = np.full(M, -1, dtype=np.int32)
for pi, pg in enumerate(pages):
    if pg.get("aux"):
        continue
    vi = len(vol_files)
    vol_files.append(pg["f"])
    for li, (t, k) in enumerate(zip(pg["u"], pg["k"])):
        if k != "t":
            continue
        ri = rowidx.get((pi, li))
        if ri is not None:
            vol_of_row[ri] = vi

owner = np.full(n_v, -1, dtype=np.int32)
for v in range(n_v):
    ri = int(v2row[v])
    if ri >= 0 and ri < M:
        owner[v] = vol_of_row[ri]

print("册数 = %d，韵句 = %d，已认领 = %d"
      % (len(vol_files), n_v, int((owner >= 0).sum())), flush=True)

# ---- owner 序列区段 ----
segs = []
cur = None
start = 0
for v in range(n_v):
    o = int(owner[v])
    if o != cur:
        if cur is not None:
            segs.append((start, v - 1, cur))
        cur = o
        start = v
segs.append((start, n_v - 1, cur))

print("\n=== owner 区段数 = %d ===" % len(segs))
print("前 5 段：")
for s in segs[:5]:
    print("   V%-8d..%-8d  册%s" % (s[0], s[1], vol_files[s[2]][:22]))

# 回跳检测：相邻区段的册序号倒退
print("\n=== 回跳区段（册序号倒退）===")
bad = 0
prev_vi = None
prev_name = None
for (a, b, vi) in segs:
    if vi < 0:
        continue
    if prev_vi is not None and vi < prev_vi:
        bad += 1
        print("   V%-8d..%-8d  %s  ←  上一段 %s"
              % (a, b, vol_files[vi][:26], prev_name))
    prev_vi = vi
    prev_name = vol_files[vi][:26]
print("   回跳区段数 = %d" % bad)

# 各册被认领的韵句区间
print("\n=== 册 64~70 / 76~79 的韵句归属 ===")
for vi, name in enumerate(vol_files):
    tag = name[:26]
    if not any(k in tag for k in ("_6", "_7")):
        continue
    vs = np.where(owner == vi)[0]
    if len(vs) == 0:
        print("   %-28s （无韵句认领）" % tag)
        continue
    print("   %-28s V%-8d..%-8d  共 %d 句" % (tag, vs.min(), vs.max(), len(vs)))

# 册77 倒序册：owner 是否仍正确（册77 的韵句号应比册76 小、册78 大）
def vol_index_of(name):
    return vol_files.index(name)

print("\n=== 册76/77/78 的韵句号区间（验证册77 倒序已归位）===")
for vi, name in enumerate(vol_files):
    if any(k in name for k in ("_076", "_077", "_078", "_076_", "_077_", "_078_")):
        vs = np.where(owner == vi)[0]
        if len(vs):
            print("   %-28s V%-8d..%-8d  共 %d 句" % (name[:28], vs.min(), vs.max(), len(vs)))

# 韵句号 vs 册号：应为单调（除册66/67）
print("\n=== 韵句号 → 册号 映射的单调性检查 ===")
seq = [(int(v), int(owner[v])) for v in range(n_v) if owner[v] >= 0]
viol = []
for i in range(1, len(seq)):
    if seq[i][1] < seq[i - 1][1]:
        viol.append((seq[i - 1], seq[i]))
print("   非单调对 = %d" % len(viol))
for x in viol[:20]:
    print("      V%d(册%s) → V%d(册%s)"
          % (x[0][0], vol_files[x[0][1]][:20], x[1][0], vol_files[x[1][1]][:20]))
