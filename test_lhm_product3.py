# -*- coding: utf-8 -*-
"""成品脚本小规模端到端试跑：只取前 3 册，验证输出格式与统计口径。

用 line_map8（已产出）作为对齐表，截取前 3 册的行/韵句，
跑一遍 lhm_make_product3 的核心逻辑，输出到临时目录。
"""
import os, sys, json, collections
sys.stdout.reconfigure(encoding="utf-8")
BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

import numpy as np
from lhm_align_line import load_v98_verses
from lhm_align_dp import load_rows
import lhm_make_product3 as P

# ---- 取前 3 册 ----
base = json.load(open(os.path.join(BASE, "work", "lhm_teng_base3.json"), encoding="utf-8"))
pages = base["pages"]
rows = load_rows(pages)
byf = collections.OrderedDict()
for i, (h, pi, li) in enumerate(rows):
    byf.setdefault(pages[pi]["f"], []).append(i)
first3 = list(byf.keys())[:3]
r1 = byf[first3[2]][-1] + 1
print("前 3 册：%s ... 行 0..%d" % ([f[:12] for f in first3], r1))

z = np.load(os.path.join(BASE, "work", "lhm_align_page", "line_map8.npz"))
row2v = z["row2v"].copy(); v2row = z["v2row"].copy(); vconf = z["vconf"]
# 截断
row2v[r1:] = -1
vmax = int(row2v.max())
v2row[vmax + 1:] = -1

verses = load_v98_verses(verbose=True)
vtexts = [v[1] for v in verses]
vpuncts = [v[2] if len(v) > 2 else "" for v in verses]
rtexts = [r[0] for r in rows]
rsimp = [P._t2s.convert(t) for t in rtexts]

print("字符级对齐 ...", flush=True)
info = {}
for ri in range(r1):
    v = int(row2v[ri])
    if v < 0:
        continue
    pairs, miss, wrong, extra = P.align_chars(rsimp[ri], vtexts[v])
    info[ri] = {"v": v, "pairs": pairs, "miss": miss, "wrong": wrong, "extra": extra}
print("  处理 %d 行" % len(info))

# 统计
nmiss = sum(len(d["miss"]) for d in info.values())
nwrong = sum(len(d["wrong"]) for d in info.values())
nextra = sum(len(d["extra"]) for d in info.values())
print("  补字 %d，讹字 %d，行内余字 %d" % (nmiss, nwrong, nextra))

# 抽样看输出
print("\n=== 抽样（前 12 个已对齐行）===")
cnt = 0
for ri in range(r1):
    if ri not in info:
        continue
    d = info[ri]
    v = d["v"]
    vtext = vtexts[v]
    byv = {ib: ia for ia, ib in d["pairs"]}
    s = []
    for ib in range(len(vtext)):
        if ib in byv:
            s.append(rsimp[ri][byv[ib]])
        else:
            s.append(P._s2t.convert(vtext[ib]))
    print("  行%-6d 誊印:%s" % (ri, rsimp[ri]))
    print("         1998:%s" % vtext)
    print("         校订:%s%s" % ("".join(s), vpuncts[v]))
    if d["miss"]:
        print("         补字:%s" % "".join(vtext[ib] for ib in d["miss"]))
    if d["wrong"]:
        print("         讹字:%s" % "".join(w[2] for w in d["wrong"]))
    if d["extra"]:
        print("         余字:%s" % "".join(rsimp[ri][ia] for ia in d["extra"]))
    cnt += 1
    if cnt >= 12:
        break

# 长度一致性
print("\n=== 行长分布（前 3 册）===")
c = collections.Counter(len(rsimp[ri]) for ri in range(r1) if ri in info)
print("  ", sorted(c.items()))
