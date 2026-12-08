# -*- coding: utf-8 -*-
"""抽检「切分」产生的异文条目（校记里最可疑的一类）。
切分是把一行拆成多段、每段认领一个韵句 —— 若段边界切错，
就会把**同一个韵句的字**拆到两个韵句上，产生**假异文**。
所以要人工看：切出的段是否真的对应那个韵句。

输出：段文本 / 韵句底本 / 逐字对照（对齐位=相同字）
"""
import argparse
import json
import random
import re
import sys

import numpy as np

sys.path.insert(0, ".")
from lhm_align_dp import load_rows
from lhm_align_line import load_v98_verses
import opencc

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=30)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--out", default="logs/sample_split_yiwen.txt")
a = ap.parse_args()

_d = json.load(open("work/lhm_teng_base3.json", encoding="utf-8"))
rows = load_rows(_d["pages"])
_t2s = opencc.OpenCC("t2s")
_s2t = opencc.OpenCC("s2t")
HAN = re.compile(r"[\u4e00-\u9fff]")
rhan = ["".join(HAN.findall(_t2s.convert(r[0]))) for r in rows]

lm = np.load("work/lhm_align_page/line_map12mr.npz", allow_pickle=True)
row2v = lm["row2v"]
v2row = lm["v2row"]
verses = load_v98_verses(verbose=False)
vtexts = [v[1] for v in verses]

sp = np.load("work/lhm_align_page/split_map.npz", allow_pickle=True)
s_ri = sp["spl_ri"].astype(np.int64)
s_off = sp["spl_off"].astype(np.int64)
s_v = sp["spl_v"].astype(np.int64)
s_lcs = sp["spl_lcs"].astype(np.int64)

# 段序
order = np.lexsort((s_off[:, 0], s_ri))
s_ri2, s_off2, s_v2, s_lcs2 = s_ri[order], s_off[order], s_v[order], s_lcs[order]
seg_idx = np.zeros(len(s_ri2), dtype=np.int64)
cur, k = -1, 0
for i in range(len(s_ri2)):
    if s_ri2[i] != cur:
        cur, k = s_ri2[i], 0
    seg_idx[i] = k
    k += 1

# 切分产生的「非首段」条目：这些韵句原本是补行（异文全丢）
cands = []
for i in range(len(s_ri2)):
    if seg_idx[i] < 1:
        continue
    ri = int(s_ri2[i])
    v = int(s_v2[i])
    if v2row[v] >= 0:
        continue
    a0, a1 = int(s_off2[i][0]), int(s_off2[i][1])
    seg = rhan[ri][a0:a1]
    if not seg or v >= len(vtexts):
        continue
    B = vtexts[v]
    # 只看「有实质差异」的：LCS 不足
    if int(s_lcs2[i]) >= min(len(seg), len(B)):
        continue
    cands.append((ri, int(seg_idx[i]), v, a0, a1, seg, B, int(s_lcs2[i])))

print("切分产生的差异条目候选：%d 条" % len(cands))
random.seed(a.seed)
pick = random.sample(cands, min(a.n, len(cands)))

out = []
out.append("=" * 78)
out.append("《榴花梦》切分异文人工抽检  （样本 %d / 候选 %d）" % (len(pick), len(cands)))
out.append("=" * 78)
out.append("")
out.append("判读标准：")
out.append("  ① 段文本与韵句底本**逐字对应** ⇒ 该段确实属于这个韵句（切分正确）")
out.append("  ② 段文本里出现**韵句里没有的字**、且这些字连成另一个韵句 ⇒ 段边界切错")
out.append("  ③ 单字不同 ⇒ 可能是 OCR 讹字，也可能真异文")
out.append("")
for ri, si, v, a0, a1, seg, B, lc in pick:
    line = "行%-7d 段%d [字%d..%d) V%-7d LCS=%d" % (ri, si, a0, a1, v, lc)
    out.append(line)
    out.append("   段：%s" % _s2t.convert(seg))
    out.append("   正：%s" % _s2t.convert(B))
    # 逐字标出不同
    s = list(_s2t.convert(seg))
    b = list(_s2t.convert(B))
    marks = []
    for j in range(min(len(s), len(b))):
        marks.append("·" if s[j] == b[j] else "▲")
    out.append("   对：%s   （·相同 ▲不同）" % "".join(marks))
    out.append("")

with open(a.out, "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("已写出 %s" % a.out)
