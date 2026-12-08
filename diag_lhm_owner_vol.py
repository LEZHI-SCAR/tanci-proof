# -*- coding: utf-8 -*-
"""诊断（v2）：按**册**聚合后的册序诊断。

上版诊断发现 `pages` 是 29,436 条**页级**条目（不是 186 条册级），
故旧成品里的册首标记是「册号变化时插入」⇒ 180 个。
本脚本按册聚合，验证内容序（韵句号升序）下的册序走向。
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

ALIGN = os.path.join(BASE, "work", "lhm_align_page", "line_map12mr.npz")
BASEJSON = os.path.join(BASE, "work", "lhm_teng_base3.json")
RE_VOLNUM = re.compile(r"^(\d{1,3})_")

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

# ---- 行 → 册（按文件名前导册号聚合） ----
vol_no_of_row = np.full(M, -1, dtype=np.int32)
vol_names = {}
aux_pages = 0
for pi, pg in enumerate(pages):
    if pg.get("aux"):
        aux_pages += 1
        continue
    f = pg["f"]
    m = RE_VOLNUM.match(f)
    vn = int(m.group(1)) if m else -1
    if vn < 0:
        continue
    vol_names[vn] = f.replace("_RapidOCRver_", "").replace(".txt", "")
    for li, (t, k) in enumerate(zip(pg["u"], pg["k"])):
        if k != "t":
            continue
        ri = rowidx.get((pi, li))
        if ri is not None:
            vol_no_of_row[ri] = vn

print("页条目 %d（附册页 %d），册号种类 %d"
      % (len(pages), aux_pages, len(vol_names)), flush=True)

# ---- 韵句 → 册号 ----
owner_vn = np.full(n_v, -1, dtype=np.int32)
for v in range(n_v):
    ri = int(v2row[v])
    if ri >= 0 and ri < M:
        owner_vn[v] = vol_no_of_row[ri]

print("已认领韵句 %d / %d" % (int((owner_vn >= 0).sum()), n_v), flush=True)

# ---- 内容序下的册序区段 ----
segs = []
cur, start = None, 0
for v in range(n_v):
    o = int(owner_vn[v])
    if o != cur:
        if cur is not None:
            segs.append((start, v - 1, cur))
        cur, start = o, v
segs.append((start, n_v - 1, cur))

print("\n=== 内容序下的册序区段 = %d ===" % len(segs))
for a, b, vn in segs:
    if vn < 0:
        print("   V%-8d..%-8d  （未认领）" % (a, b))
    else:
        print("   V%-8d..%-8d  册%03d  %s" % (a, b, vn, vol_names.get(vn, "?")[:34]))

# ---- 回跳 ----
print("\n=== 册序回跳 ===")
prev = None
n_back = 0
for a, b, vn in segs:
    if vn < 0 or prev is None:
        prev = vn
        continue
    if vn < prev:
        n_back += 1
        print("   册%03d → 册%03d （V%d 处）" % (prev, vn, a))
    prev = vn
print("   回跳次数 = %d" % n_back)
