# -*- coding: utf-8 -*-
"""对**已对齐的行对**做字符级解剖：查清誊印侧到底缺什么。

这是最直接的证据：行 i 已对齐到韵句 v，两边逐字比，
看誊印侧缺字的位置是否集中在行首/行尾（=> 行被错切，可重切）
还是散布在行中（=> 真丢字，OCR 失败）。
"""
import os, re, sys, json, collections
sys.stdout.reconfigure(encoding="utf-8")
BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

import numpy as np
from lhm_align_dp import load_rows
from lhm_align_line import load_v98_verses
from lhm_align_row7 import T2S

HAN = re.compile(r"[\u3400-\u9fff]")

ap_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    BASE, "work", "lhm_align_page", "line_map9.npz")
N = int(sys.argv[2]) if len(sys.argv) > 2 else 4000

base = json.load(open(os.path.join(BASE, "work", "lhm_teng_base3.json"), encoding="utf-8"))
rows = load_rows(base["pages"])
z = np.load(ap_path)
row2v = z["row2v"]
vconf = z["vconf"]
verses = load_v98_verses(verbose=False)
vtexts = [v[1] for v in verses]

hit = np.where(row2v >= 0)[0]
rng = np.random.default_rng(7)
pick = rng.choice(hit, size=min(N, len(hit)), replace=False)

head_miss = collections.Counter()
tail_miss = collections.Counter()
mid_miss = collections.Counter()
lendiff = collections.Counter()
n_t = n_h = n_m = 0
examples = []
for ri in pick:
    ri = int(ri)
    v = int(row2v[ri])
    A = "".join(HAN.findall(T2S.convert(rows[ri][0])))
    B = "".join(HAN.findall(T2S.convert(vtexts[v])))
    if not A or not B:
        continue
    lendiff[len(A) - len(B)] += 1
    # 找 B 中不在 A 的字（按多重集）
    from collections import Counter
    ca, cb = Counter(A), Counter(B)
    miss = list((cb - ca).elements())
    if not miss:
        n_t += 1
        continue
    # 缺失字在 B 中的位置
    used = set()
    for ch in miss:
        # B 中该字的位置（从后往前找未用的）
        idxs = [k for k in range(len(B)) if B[k] == ch and k not in used]
        if not idxs:
            continue
        k = idxs[0]
        used.add(k)
        if k == 0:
            head_miss[1] += 1
        elif k == len(B) - 1:
            tail_miss[1] += 1
        else:
            mid_miss[k] += 1
    if len(examples) < 15 and (len(A) - len(B)) < -1:
        examples.append((ri, A, B, miss))

print("样本 %d 对（来自 %s）" % (len(pick), os.path.basename(ap_path)))
print("\n行长 - 韵句长 分布（负 = 誊印短）：")
for k in sorted(lendiff)[:12]:
    print("   %+3d : %5d (%.1f%%)" % (k, lendiff[k], 100.0 * lendiff[k] / len(pick)))
print("   ... 正差(誊印长) 合计 %d" % sum(v for k, v in lendiff.items() if k > 0))

tot_miss = head_miss[1] + tail_miss[1] + sum(mid_miss.values())
if tot_miss:
    print("\n誊印侧缺失字的位置分布（1998 有、誊印无）：")
    print("   行首: %5d (%.1f%%)" % (head_miss[1], 100.0 * head_miss[1] / tot_miss))
    print("   行尾: %5d (%.1f%%)" % (tail_miss[1], 100.0 * tail_miss[1] / tot_miss))
    print("   行中: %5d (%.1f%%)" % (sum(mid_miss.values()),
                                   100.0 * sum(mid_miss.values()) / tot_miss))
    print("   行中按位置:", dict(sorted(mid_miss.items())[:10]))

print("\n完全无缺失的行: %d / %d (%.1f%%)" % (n_t, len(pick), 100.0 * n_t / len(pick)))
print("\n誊印明显偏短的样例：")
for ri, A, B, miss in examples:
    print("   行%-7d 誊印(%d):%s" % (ri, len(A), A))
    print("             1998(%d):%s   缺:%s" % (len(B), B, "".join(miss)))
