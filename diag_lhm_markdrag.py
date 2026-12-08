# -*- coding: utf-8 -*-
"""综合诊断：结构标记行对册起点对齐的拖拽效应。

三个问题
--------
① 誊印侧标记行（册标「第X册」/卷标「第X卷」/书眉「X花Y」/曲牌「第X套」）
   在册内的位置分布 —— 是否集中在册首？
② 它们匹配到的 1998 韵句是什么？会不会把整册起点拉偏？
③ 1998 侧的 3,266 条「第X卷」卷标韵句，誊印侧有对应行吗？
"""
import os
import re
import sys
import json
import collections

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_dp import load_rows
from lhm_align_line import load_v98_verses

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")

DIG = "0-9０-９零〇○一二三四五六七八九十百千万萬廿卅兩两壹贰叁肆伍陆柒捌玖拾佰仟"
RE_MARK = re.compile(r"^第[%s]*[%s卷冊册回巷州珊蕾拳壶春琴奏界长世中套]$" % (DIG, DIG))
RE_SHUME = re.compile(r"^[榴相柏福油穆稻梅细描槐能只動手宝然榴][花][夢萝事亭荟蔓落漫学爱梦]$")
RE_V98 = re.compile(r"^第[%s]*卷$" % DIG)

d = json.load(open(os.path.join(BASE, "work", "lhm_teng_base3.json"), encoding="utf-8"))
pages = d["pages"]
rows = load_rows(pages)
verses = load_v98_verses(verbose=False)
vtexts = [v[1] for v in verses]

z = np.load(os.path.join(OUTDIR, "line_map8.npz"))
row2v, vconf = z["row2v"], z["vconf"]

byf = collections.OrderedDict()
for i, (h, pi, li) in enumerate(rows):
    byf.setdefault(pages[pi]["f"], []).append((i, h.strip()))

# ---- ① 标记行在册内的位置 ----
poscnt = collections.Counter()
mark_rows = []
for f, lst in byf.items():
    for k, (i, t) in enumerate(lst):
        if RE_MARK.match(t) or RE_SHUME.match(t):
            poscnt[k] += 1
            mark_rows.append((i, f, k, t))
print("标记行总数 %d" % len(mark_rows))
print("册内位置分布（前 12）:", [(p, poscnt[p]) for p in sorted(poscnt)[:12]])
print("位置>=12 的标记行: %d" % sum(v for k, v in poscnt.items() if k >= 12))

# ---- ② 标记行的匹配去向 ----
print("\n标记行的匹配去向（前 30）:")
shown = 0
for i, f, k, t in mark_rows:
    if shown >= 30:
        break
    v = int(row2v[i])
    if v >= 0:
        print("  pos%-3d %-14s -> V%-7d %.2f | %s" % (k, t[:14], v, vconf[i],
                                                  vtexts[v][:14]))
    else:
        print("  pos%-3d %-14s -> 未对齐" % (k, t[:14]))
    shown += 1

# 标记行匹配到的韵句里，有多少是 1998 卷标？
hit_v98mark = 0
hit_other = 0
for i, f, k, t in mark_rows:
    v = int(row2v[i])
    if v >= 0:
        if RE_V98.match(vtexts[v].strip()):
            hit_v98mark += 1
        else:
            hit_other += 1
print("\n标记行 -> 1998 卷标韵句: %d；-> 其他韵句: %d" % (hit_v98mark, hit_other))

# ---- ③ 1998 卷标韵句的邻域 & 是否真为独立卷起点 ----
vm_idx = [i for i, v in enumerate(verses) if RE_V98.match(v[1].strip())]
print("\n1998 卷标韵句 %d 条" % len(vm_idx))
# 它们的上一条是什么？相邻两条卷标之间隔多少韵句？
gaps = [vm_idx[i + 1] - vm_idx[i] for i in range(len(vm_idx) - 1)]
gaps = np.array(gaps)
print("相邻卷标间隔: 中位 %.0f  p10 %.0f  p90 %.0f  max %d"
      % (np.median(gaps), np.percentile(gaps, 10), np.percentile(gaps, 90), gaps.max()))
print("1998 侧每卷约含 %.0f 韵句" % np.median(gaps))

# 誊印每册行数中位 3228 -> 若 1 册 ≈ %.1f 卷
print("誊印每册行数中位 3228  =>  1 册 ≈ %.1f 卷" % (3228 / np.median(gaps)))

# ---- ④ 1998 卷标韵句有没有被誊印行匹配上？----
claimed_vm = sum(1 for v in vm_idx if z["v2row"][v] >= 0)
print("1998 卷标被认领: %d / %d" % (claimed_vm, len(vm_idx)))
# 认领它的誊印行是什么形态？
print("认领卷标的誊印行样例:")
shown = 0
for v in vm_idx:
    r = int(z["v2row"][v])
    if r >= 0 and shown < 20:
        print("   V%-7d %-8s <- 行%-7d %-14s (%.2f)"
              % (v, vtexts[v][:8], r, rows[r][0][:14], vconf[r]))
        shown += 1
