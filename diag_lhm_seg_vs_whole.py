# -*- coding: utf-8 -*-
"""诊断：长行韵句的「整行比对」vs「第 0 段比对」的差异。
第 0 段 = 行首到第 1 个切点，精确对应原对齐表认领的那个韵句。
若第 0 段的 conf 明显更高、残字明显更少 ⇒ 应以第 0 段替代整行比对。
"""
import sys
import json
import numpy as np
import collections

sys.path.insert(0, ".")
BASE = "."
from lhm_align_line import load_v98_verses

AL = "work/lhm_align_page/line_map12mr.npz"
SP = "work/lhm_align_page/split_map.npz"

lm = np.load(AL, allow_pickle=True)
sm = np.load(SP, allow_pickle=True)
row2v = lm["row2v"]
v2row = lm["v2row"]

s_ri = sm["spl_ri"].astype(np.int64)
s_off = sm["spl_off"].astype(np.int64)
s_v = sm["spl_v"].astype(np.int64)
s_conf = sm["spl_conf"].astype(np.float32)

by_row = collections.OrderedDict()
for k in range(len(s_ri)):
    by_row.setdefault(int(s_ri[k]), []).append(k)

# ---- 段是否从 0 开始、是否连续覆盖 ----
n_start0 = 0
n_contig = 0
n_gap = 0
for ri, ks in by_row.items():
    ks.sort(key=lambda k: s_off[k][0])
    if int(s_off[ks[0]][0]) == 0:
        n_start0 += 1
    prev_end = None
    okc = True
    for k in ks:
        a, b = int(s_off[k][0]), int(s_off[k][1])
        if prev_end is not None and a != prev_end:
            okc = False
        prev_end = b
    if okc:
        n_contig += 1
    else:
        n_gap += 1
print("切分行 %d：首段从 0 开始 %d；段间连续 %d；有断裂/跳跃 %d"
      % (len(by_row), n_start0, n_contig, n_gap))

# ---- 首段是否等于原对齐表认领的韵句 ----
n_match = n_diff = 0
for ri, ks in by_row.items():
    ks.sort(key=lambda k: s_off[k][0])
    v0 = int(s_v[ks[0]])
    ov = int(row2v[ri])
    if v0 == ov:
        n_match += 1
    else:
        n_diff += 1
print("首段韵句 vs 原对齐认领韵句：一致 %d / 不一致 %d" % (n_match, n_diff))

# ---- 量化 conf 与残字：整行 vs 首段 ----
#  用 lhm_make_product6 的 align_chars 做字符级比对
import importlib.util
spec = importlib.util.spec_from_file_location("p6", "lhm_make_product6.py")
# 只取函数定义（避免 argparse 执行），改为直接复制实现
sys.path.insert(0, ".")
from lhm_align_row7 import build_codes

# 简化：调用 product6 里的 align_chars —— 用 exec 抽取
import re
src = io = None
import io as _io
src = _io.open("lhm_make_product6.py", encoding="utf-8").read()
m = re.search(r"\ndef align_chars\(.*?\n(?=\ndef )", src, re.S)
code = m.group(0) if m else None
ns = {'np': np}
exec(code, ns)
align_chars = ns["align_chars"]

from lhm_align_line import load_v98_verses as _lv
verses = _lv(verbose=False)
vtexts = [v[1] for v in verses]

# 誊印行文本：按 product6 的装载方式
import opencc
from lhm_align_dp import load_rows
_d = json.load(open("work/lhm_teng_base3.json", encoding="utf-8"))
rows = load_rows(_d["pages"])
_t2s = opencc.OpenCC("t2s")
HAN = re.compile(r"[\u4e00-\u9fff]")
rhan = ["".join(HAN.findall(_t2s.convert(r[0]))) for r in rows]

whole_conf, seg_conf = [], []
whole_extra, seg_extra = [], []
whole_wrong, seg_wrong = [], []
n = 0
for ri, ks in by_row.items():
    if n >= 3000:
        break
    ks.sort(key=lambda k: s_off[k][0])
    v0 = int(s_v[ks[0]])
    if v0 != int(row2v[ri]):
        continue
    if v0 >= len(vtexts):
        continue
    n += 1
    whole = rhan[ri]
    seg = whole[int(s_off[ks[0]][0]):int(s_off[ks[0]][1])]
    B = vtexts[v0]
    if not seg or not B:
        continue
    p1, m1, w1, e1 = align_chars(whole, B)
    p2, m2, w2, e2 = align_chars(seg, B)
    d1 = max(1.0, float(min(len(whole), len(B))))
    d2 = max(1.0, float(min(len(seg), len(B))))
    whole_conf.append(len(p1) / d1)
    seg_conf.append(len(p2) / d2)
    whole_extra.append(len(e1))
    seg_extra.append(len(e2))
    whole_wrong.append(len(w1))
    seg_wrong.append(len(w2))

print("\n样本 %d 行" % n)
def q(a, name):
    a = np.array(a, dtype=float)
    print("  %-18s 中位 %6.3f  均值 %6.3f  p75 %6.3f" %
          (name, np.median(a), a.mean(), np.percentile(a, 75)))
q(whole_conf, "整行比对 conf")
q(seg_conf,   "首段比对 conf")
print("  过 0.60 闸：整行 %.1f%%  首段 %.1f%%" %
      (100*np.mean(np.array(whole_conf) >= 0.60), 100*np.mean(np.array(seg_conf) >= 0.60)))
print("  过 0.85 闸：整行 %.1f%%  首段 %.1f%%" %
      (100*np.mean(np.array(whole_conf) >= 0.85), 100*np.mean(np.array(seg_conf) >= 0.85)))
we = np.array(whole_extra, float); se = np.array(seg_extra, float)
print("\n  残字数：整行 中位 %.1f 合计 %d ｜ 首段 中位 %.1f 合计 %d"
      % (np.median(we), we.sum(), np.median(se), se.sum()))
ww = np.array(whole_wrong, float); sw = np.array(seg_wrong, float)
print("  错字数：整行 中位 %.1f 合计 %d ｜ 首段 中位 %.1f 合计 %d"
      % (np.median(ww), ww.sum(), np.median(sw), sw.sum()))
