# -*- coding: utf-8 -*-
"""诊断 1998 侧的「第X卷」结构性韵句，以及誊印侧册首结构行。

两侧的卷/册标记在文本上高度相似（「第X卷」vs「第X册」），
相似度可达 0.33~0.67 → DP 会把它们互相匹配，把整册起点拉偏。
必须两侧同时剔除。
"""
import os
import re
import sys
import json
import collections

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_line import load_v98_verses

BASE = r"D:\Program Files\WorkBuddy\bshtmp"

DIG = "0-9０-９零〇○一二三四五六七八九十百千万萬廿卅兩两壹贰叁肆伍陆柒捌玖拾佰仟"
# 1998 侧：卷标，末尾是「卷」（简体）
RE_V98 = re.compile(r"^第[%s]+卷$" % DIG)
# 誊印侧：册/卷标记，末尾含各种 OCR 变体
SUF = "卷巻冊册回巷州珊蕾拳壶春琴奏界长世中珊"
RE_TG = re.compile(r"^第[%s]+[%s]$" % (DIG, SUF))
# 誊印侧：纯数字行（卷号）
RE_TG_NUM = re.compile(r"^[%s]+$" % DIG)

verses = load_v98_verses(verbose=False)
print("1998 韵句 %d" % len(verses))
hits = [(i, v) for i, v in enumerate(verses) if RE_V98.match(v[1].strip())]
print("1998 侧「第X卷」结构韵句: %d 条" % len(hits))
for i, v in hits[:40]:
    print("   V%-7d %-16s | 上下文: %s" % (i, v[1][:16],
          " / ".join(verses[j][1][:8] for j in range(max(0, i - 1), min(len(verses), i + 2)))))
# 末尾字符统计
tails = collections.Counter(v[1].strip()[-1] for i, v in hits)
print("末尾字分布:", dict(tails))

# 更宽：任何以「第」开头且末字是卷/册类
RE_V98B = re.compile(r"^第[%s]*[%s]$" % (DIG, "卷巻冊册"))
hits2 = [(i, v) for i, v in enumerate(verses) if RE_V98B.match(v[1].strip())]
print("1998 侧宽口径「第…卷/册」: %d 条" % len(hits2))
for i, v in hits2[:60]:
    print("   V%-7d %s" % (i, v[1][:20]))
