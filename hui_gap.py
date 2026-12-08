# -*- coding: utf-8 -*-
"""定位漏检回目的起始页。

已确认全书 33 回（版心最大观测「三十三」）。强锚 + 目录联句锚共定位 28 个，
缺 5 个：第 15、28、30、31、32 回。

漏检原因：回目标题行 OCR 失败（整行读成乱码或被并入相邻行）。

补救判据：弹词回目体例 = 「第X回」(3-6字短行) + 联句上句(7字) + 联句下句(7字)。
在已知锚点区间内，扫描「短行 + 7+7 对句」模式，定位漏检的回目。
"""
import os, sys, re, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from hui_global import RE_HUI

base = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\book_base.json", encoding="utf-8"))
pages = [(p["p"], p["u"]) for p in base["pages"]]

PUNCT = "，。！？、；：　 \t"
def hl(s):
    return len([c for c in s if c.strip() and c not in PUNCT])

# 已知锚点（页, 回号）
anchors = [(12, 1), (49, 2), (84, 3), (126, 4), (159, 5), (196, 6), (234, 7),
           (284, 8), (328, 9), (364, 10), (402, 11), (444, 12), (484, 13),
           (517, 14), (598, 16), (643, 17), (685, 18), (723, 19), (759, 20),
           (799, 21), (834, 22), (877, 23), (915, 24), (962, 25), (999, 26),
           (1037, 27), (1126, 29), (1267, 33)]
print("已知锚点: %d 个" % len(anchors))

# 需要补的区间（按版心观测推断）
gaps = [(517, 598, 15), (1037, 1126, 28), (1126, 1267, 30), (1126, 1267, 31),
        (1126, 1267, 32)]

for lo, hi, want in gaps:
    print()
    print("=" * 90)
    print("寻找第 %d 回（区间 p%d..p%d）" % (want, lo, hi))
    print("=" * 90)
    for pno, units in pages:
        if not (lo <= pno < hi):
            continue
        n = len(units)
        for i, u in enumerate(units):
            s = u.strip()
            if not s or hl(s) > 9:
                continue
            # 短标题行（2-6 字）后面跟 7 字行
            if not (2 <= hl(s) <= 6):
                continue
            nxt = units[i + 1].strip() if i + 1 < n else ""
            nxt2 = units[i + 2].strip() if i + 2 < n else ""
            if hl(nxt) == 7 and hl(nxt2) == 7:
                print("  p%-5d [%3d] 标题=%-8s 联句1=%-8s 联句2=%s"
                      % (pno, i, s, nxt, nxt2))
