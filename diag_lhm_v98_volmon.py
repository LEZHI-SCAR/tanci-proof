# -*- coding: utf-8 -*-
"""诊断（v3）：1998 侧卷标序列的单调性 + 誊印册66/67 的内容区间对照。

目的
----
正文改为「按韵句号升序」重建后，卷标序列必须就是 1998 侧的卷标序列。
需先确认 **1998 侧本身**的卷序单调（否则重建出来仍不是一本正常的书）。
同时核对誊印 66/67 的装订错序事实。
"""
import os
import re
import sys

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_line import load_v98_verses

RE_VOLMARK = re.compile(r"^第[0-9０-９零〇○一二三四五六七八九十百千万萬廿卅兩两"
                        r"壹贰叁肆伍陆柒捌玖拾佰仟]*卷$")

CN = {"零": 0, "〇": 0, "○": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
      "六": 6, "七": 7, "八": 8, "九": 9, "两": 2, "兩": 2}


def cn2num(s):
    """中文数字 → int（支持到万级）。"""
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

print("\n=== 1998 侧卷标 %d 条 ===" % len(marks))
bad = [(a, b) for (a, b) in zip(marks, marks[1:])
       if a[2] is not None and b[2] is not None and b[2] <= a[2]]
print("非递增处 = %d" % len(bad))
for (a, b) in bad[:15]:
    print("   V%-8d %s(%s) → V%-8d %s(%s)"
          % (a[0], a[1], a[2], b[0], b[1], b[2]))

nums = [m[2] for m in marks if m[2] is not None]
if nums:
    print("卷号范围 = %s ~ %s，个数 = %d，唯一值 = %d"
          % (nums[0], nums[-1], len(nums), len(set(nums))))
    miss = sorted(set(range(min(nums), max(nums) + 1)) - set(nums))
    print("缺号 = %d 个：%s" % (len(miss), miss[:30]))

# 卷首卷末的韵句号
print("\n=== 首尾各 5 条卷标 ===")
for m in marks[:5] + marks[-5:]:
    print("   V%-8d  %s" % (m[0], m[1]))
