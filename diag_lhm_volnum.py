# -*- coding: utf-8 -*-
"""识别誊印侧卷标行（每 ~205 行一个），为「卷级锚点」做准备。

依据
----
① 1998 侧每 205 韵句一个「第X卷」卷标（共 3,273 条）；
② 誊印侧册首两行分别是「册号」与「起始卷号」，且卷号比 1998 恒定大 1
   （誊印「第贰拾玖卷」↔ 1998「第二八卷」）；
③ 誊印册内每 ~205 行应有一个卷标行。

目标：把卷标行从正文中区分出来。
判据（按可靠性排序）：
  A. 形如「第+数字+卷/册类」                —— 册首
  B. 纯汉字数字串（第二十六 / 三十九 / 五十一）—— 卷号
  C. 「数字+卷的 OCR 变体」（五十一春 / 六十力 / 肆拾叁春）
必须与「正常正文行」区分：正文行多为 7 字或 14~15 字（合并列），
短行（3~5 字）多是散曲短句，需靠位置周期性 + 序列一致性来判。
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

CN_NUM = "〇零一二三四五六七八九十百千万萬廿卅兩两壹贰叁肆伍陆柒捌玖拾佰仟"
DIG = "0-9０-９" + CN_NUM

# A. 第X卷/册 类
RE_A = re.compile(r"^第[%s]*[卷巻冊册回巷州珊蕾拳壶春琴奏界长世中套巨叁弍]$" % DIG)
# B. 纯数字串（无「第」）
RE_B = re.compile(r"^[%s]+$" % DIG)
# C. 数字串 + 「卷」的 OCR 变体（1~3 个字）
VOL_TAIL = "卷巻冊册回巷州珊蕾拳壶春琴奏界长世中套巨叁弍掌卷"
RE_C = re.compile(r"^[%s]+[%s]$" % (DIG, VOL_TAIL))

d = json.load(open(os.path.join(BASE, "work", "lhm_teng_base3.json"), encoding="utf-8"))
pages = d["pages"]
rows = load_rows(pages)

byf = collections.OrderedDict()
for i, (h, pi, li) in enumerate(rows):
    byf.setdefault(pages[pi]["f"], []).append(i)

# ---- 1. A 类在册内的分布 ----
a_rows = []
for f, lst in byf.items():
    for k, i in enumerate(lst):
        if RE_A.match(rows[i][0].strip()):
            a_rows.append((i, f, k, rows[i][0].strip()))
print("A 类（第X卷/册）: %d 行" % len(a_rows))
print("  册内位置分布 top15:", collections.Counter(k for _, _, k, _ in a_rows).most_common(15))

# ---- 2. B 类（纯数字）候选 ----
b_rows = []
for i, (h, pi, li) in enumerate(rows):
    t = h.strip()
    if RE_B.match(t):
        b_rows.append((i, t))
print("\nB 类（纯汉字数字）: %d 行" % len(b_rows))
c = collections.Counter(t for _, t in b_rows)
print("  行型 %d 种，top20:" % len(c))
for t, n in c.most_common(20):
    print("    %-8s x%d" % (t, n))

# ---- 3. C 类候选 ----
c_rows = []
for i, (h, pi, li) in enumerate(rows):
    t = h.strip()
    if RE_C.match(t):
        c_rows.append((i, t))
print("\nC 类（数字+卷变体）: %d 行" % len(c_rows))
c2 = collections.Counter(t for _, t in c_rows)
print("  行型 %d 种，top25:" % len(c2))
for t, n in c2.most_common(25):
    print("    %-8s x%d" % (t, n))

# ---- 4. 全书短行（3~6 字）里未被 A/B/C 覆盖的比例 ----
short = [(i, rows[i][0].strip()) for i in range(len(rows)) if 3 <= len(rows[i][0].strip()) <= 6]
covered = set(i for i, _ in a_rows) | set(i for i, _ in b_rows) | set(i for i, _ in c_rows)
print("\n短行(3~6字)共 %d 行，A/B/C 覆盖 %d 行（%.1f%%），未覆盖 %d 行"
      % (len(short), sum(1 for i, _ in short if i in covered),
         100.0 * sum(1 for i, _ in short if i in covered) / max(1, len(short)),
         sum(1 for i, _ in short if i not in covered)))
