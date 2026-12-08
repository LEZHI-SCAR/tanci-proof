# -*- coding: utf-8 -*-
"""诊断：切分段认领的韵句，是否与原对齐表 v2row 已认领的韵句重叠？
若重叠 ⇒ 同一韵句会在校记里出现两条异文记录（整体比对 + 切分比对）。
"""
import numpy as np
import sys

BASE = "."
AL = "work/lhm_align_page/line_map12mr.npz"
SP = "work/lhm_align_page/split_map.npz"

lm = np.load(AL, allow_pickle=True)
sm = np.load(SP, allow_pickle=True)
v2row = lm["v2row"]
row2v = lm["row2v"]

print("对齐表键：%s" % list(lm.keys()))
print("切分表键：%s" % list(sm.keys()))

sp_v = sm["spl_v"]       # 每段认领的韵句
sp_row = sm["spl_ri"]    # 每段所属行
sp_off = sm["spl_off"]   # 每段在行内的起始偏移
n_seg = len(sp_v)
print("\n段数 %d，行数 %d" % (n_seg, len(set(sp_row.tolist()))))

claimed = v2row >= 0
overlap = claimed[sp_v]
n_over = int(overlap.sum())
print("切分段认领的韵句中，已被原对齐表认领的：%d / %d = %.1f%%"
      % (n_over, n_seg, 100.0 * n_over / max(1, n_seg)))

# 去掉重叠后，切分真正「新增」的韵句
new_mask = ~overlap
new_v = sp_v[new_mask]
print("切分新增（无重叠）韵句：%d 条（去重 %d）"
      % (len(new_v), len(set(new_v.tolist()))))

# 同一行内：切分段与该行原认领韵句的关系
row_orig = {}
for ri in range(len(row2v)):
    v = int(row2v[ri])
    if v >= 0:
        row_orig[ri] = v

n_same_row_seg = 0
n_skip = 0
for i in range(n_seg):
    ri = int(sp_row[i])
    ov = int(row_orig.get(ri, -1))
    if ov < 0:
        continue
    if int(sp_v[i]) == ov:
        n_same_row_seg += 1
    elif int(sp_v[i]) > ov:
        n_skip += 1
print("\n切分段与该行原认领韵句：")
print("  同一韵句（重复计数）：%d 段" % n_same_row_seg)
print("  更大韵句（跳格）：      %d 段" % n_skip)

# 重复计数的样例
shown = 0
for i in range(n_seg):
    ri = int(sp_row[i])
    ov = int(row_orig.get(ri, -1))
    if ov >= 0 and int(sp_v[i]) == ov:
        shown += 1
        if shown <= 8:
            print("  行%-7d 段%d -> V%d（原对齐亦认领）" % (ri, i, ov))
print("重复计数段数合计：%d" % n_same_row_seg)
