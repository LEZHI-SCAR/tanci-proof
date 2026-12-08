# -*- coding: utf-8 -*-
"""诊断（v4）：1998 侧卷标的出现结构。

已知：3,273 条卷标，但只有 360 个唯一卷号（1~360，无缺号）。
需查明：同一卷号为何重复？重复的间隔与规���是什么？
这决定校订本的卷标序列「逐条一致」该如何校验。
"""
import os
import re
import sys
import collections

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_line import load_v98_verses

RE_VOLMARK = re.compile(r"^第[0-9０-９零〇○一二三四五六七八九十百千万萬廿卅兩两"
                        r"壹贰叁肆伍陆柒捌玖拾佰仟]*卷$")
CN = {"零": 0, "〇": 0, "○": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
      "六": 6, "七": 7, "八": 8, "九": 9, "两": 2, "兩": 2}


def cn2num(s):
    s = s.replace("萬", "万")
    total, section, number = 0, 0, 0
    for ch in s:
        if ch in ("十", "拾"):
            section += (number or 1) * 10
            number = 0
        elif ch in ("百", "佰"):
            section += (number or 1) * 100
            number = 0
        elif ch in ("千", "仟"):
            section += (number or 1) * 1000
            number = 0
        elif ch in ("万",):
            total += (section + number) * 10000
            section = number = 0
        elif ch in CN:
            number = CN[ch]
        else:
            return None
    return total + section + number


verses = load_v98_verses(verbose=True)
marks = []
for i, v in enumerate(verses):
    t = v[1].strip()
    if RE_VOLMARK.match(t):
        marks.append((i, t, cn2num(t[1:-1])))

cnt = collections.Counter(m[2] for m in marks)
print("=== 每个卷号出现次数的分布 ===")
dist = collections.Counter(cnt.values())
for k in sorted(dist):
    print("   出现 %2d 次的卷号有 %3d 个" % (k, dist[k]))

print("\n=== 前 24 条卷标（看重复节律）===")
for m in marks[:24]:
    print("   V%-8d  %s  (num=%s)" % (m[0], m[1], m[2]))

print("\n=== 各卷号的韵句跨度（取 1~8 号）===")
byv = collections.defaultdict(list)
for m in marks:
    byv[m[2]].append(m[0])
for k in sorted(byv)[:8]:
    vs = byv[k]
    print("   卷%-4s 条数 %2d  V%s .. V%s"
          % (k, len(vs), vs[0], vs[-1]))

print("\n=== 卷号序列的「跳变」检查（唯一值序列）===")
uniq = []
for m in marks:
    if not uniq or uniq[-1] != m[2]:
        uniq.append(m[2])
print("   唯一序列长度 = %d" % len(uniq))
print("   前 20：%s" % uniq[:20])
print("   后 20：%s" % uniq[-20:])
back = [(i, uniq[i - 1], uniq[i]) for i in range(1, len(uniq))
        if uniq[i] is not None and uniq[i - 1] is not None and uniq[i] < uniq[i - 1]]
print("   唯一序列回退次数 = %d" % len(back))
for b in back[:10]:
    print("      #%d  %s → %s" % b)
