# -*- coding: utf-8 -*-
"""诊断：已认领但**切分失败**的长行（9,954 行）失败在哪一步。
切分器的拒绝条件有四类：
  A. 韵句被抢占（v2row[vv] >= 0）
  B. 找不到满足门槛的 DP 路径（各段 conf < MIN_SEG_CONF，或尾部余字 > MIN_TAIL）
  C. 增益不足（相对「只取段 1」无提升）
  D. 单调性违例
逐类统计，才知道该松哪个门槛。
"""
import json
import re
import sys
import collections

import numpy as np

sys.path.insert(0, ".")
from lhm_align_dp import load_rows
from lhm_align_line import load_v98_verses
import opencc

SEG_MIN, SEG_MAX = 3, 12
MIN_SEG_CONF = 0.50
MIN_TAIL = 4
MAX_SEG = 3
MIN_GAIN = 1

_d = json.load(open("work/lhm_teng_base3.json", encoding="utf-8"))
rows = load_rows(_d["pages"])
_t2s = opencc.OpenCC("t2s")
HAN = re.compile(r"[\u4e00-\u9fff]")
rhan = ["".join(HAN.findall(_t2s.convert(r[0]))) for r in rows]

lm = np.load("work/lhm_align_page/line_map12mr.npz", allow_pickle=True)
row2v = lm["row2v"]
v2row = lm["v2row"]
verses = load_v98_verses(verbose=False)
vtexts = [v[1] for v in verses]

sp = np.load("work/lhm_align_page/split_map.npz", allow_pickle=True)
split_rows = set(np.unique(sp["spl_ri"]).tolist())

lens = np.array([len(h) for h in rhan])
cand = [ri for ri in range(len(rows))
        if lens[ri] > 7 and row2v[ri] >= 0 and ri not in split_rows]
print("已认领但切分失败的长行：%d 行" % len(cand))

# ---- 逐行做一次「宽松版」切分，看失败原因 ----
def lcs(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0] * (len(b) + 1)
        for j, cb in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if ca == cb else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]

reason = collections.Counter()
sample = collections.defaultdict(list)
LIMIT = 2500
for ri in cand[:LIMIT]:
    row = rhan[ri]
    L = len(row)
    v0 = int(row2v[ri])
    # 后续候选韵句：v0+1 起，最多 MAX_SEG 个
    vs = [v0 + j for j in range(MAX_SEG)]
    if any(v >= len(vtexts) for v in vs):
        reason["越界"] += 1
        continue
    blocked = [v for v in vs if v2row[v] >= 0]
    # 宽松版：找单段最佳（任何长度、任何韵句），看有没有出路
    best_any = 0
    for sl in range(SEG_MIN, min(L, SEG_MAX) + 1):
        for v in vs:
            if v2row[v] >= 0:
                continue
            d = max(1.0, float(min(sl, len(vtexts[v]))))
            best_any = max(best_any, lcs(row[:sl], vtexts[v]) / d)
    # 单段最佳（与原韵句）
    d0 = max(1.0, float(min(L, len(vtexts[v0]))))
    only1 = lcs(row, vtexts[v0]) / d0
    if best_any < MIN_SEG_CONF:
        reason["A 无任何可用段（best<%.2f）" % MIN_SEG_CONF] += 1
        sample["A"].append((ri, L, round(best_any, 3), round(only1, 3)))
    elif blocked and len(blocked) == len(vs):
        reason["B 后续韵句全被抢占"] += 1
        sample["B"].append((ri, L, blocked))
    else:
        reason["C 有出路但多段 DP 未过门槛"] += 1
        sample["C"].append((ri, L, round(best_any, 3), round(only1, 3)))

print("\n失败原因分布（抽样 %d 行）：" % min(LIMIT, len(cand)))
for k, v in reason.most_common():
    print("  %-34s %6d  (%.1f%%)" % (k, v, 100.0 * v / max(1, min(LIMIT, len(cand)))))

for k in ("A", "B", "C"):
    print("\n【%s】样例：" % k)
    for s in sample[k][:6]:
        ri = s[0]
        print("  行%-7d 长%2d 字  v0=%-7d 行首12字=%s" %
              (ri, s[1], int(row2v[ri]), rhan[ri][:12]))
        if len(s) > 2:
            print("        最佳段 conf=%s  只取段1 conf=%s" % (s[2], s[3]))
        else:
            print("        抢占韵句=%s" % s[2])
