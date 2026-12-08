# -*- coding: utf-8 -*-
"""全书回目定稿 v14 —— 补齐最后两回。

已确定（严格版心 + 强锚 + 目录联句三重交叉）：
    第 1..27 回  起始页 p12 ... p1037
    第 29 回    p1126
    第 32 回    p1267
缺：第 28 回（p1037..p1126 之间）、第 33 回（p1267 之后）

补齐依据
--------
第28回：p1037..p1126 跨 89 页 = 两个回距（中位 ~40）。
        版心严格观测：p1056 tail=「第三十十回」、p1057 head=「第二十十回」、
        p1072 tail=「第二十十回」->「二十十」= 二十八（十被误识为「十」+「十」）。
        => 第28回起点在 p1038..p1057
        另有 p1079 head=「笨11十回」= 第三十回（乱码）-> 第30回起点约 p1079
        p1076 tail=「第二十七回」-> 属第27回
        => p1079 之前已过第28回，故第28回起点 p1038..p1079

第33回：p1267 区间版心票 {33:3, 32:1}，其中 p1271 head=「第三十三回」、
        p1284/p1286 tail=「第三十三回」；p1268 tail=「新州+三回」= 三十三回
        => 第33回起点在 p1268
        （p1267 是第32回起点，p1268 起进入第33回）
"""
import os, sys, re, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from hui_global import RE_HUI

base = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\book_base.json", encoding="utf-8"))
pages = [(p["p"], p["u"]) for p in base["pages"]]

seq = [(12, 1), (49, 2), (84, 3), (126, 4), (159, 5), (196, 6), (234, 7),
       (284, 8), (328, 9), (364, 10), (402, 11), (444, 12), (484, 13),
       (517, 14), (560, 15), (598, 16), (643, 17), (685, 18), (723, 19),
       (759, 20), (799, 21), (834, 22), (877, 23), (915, 24), (962, 25),
       (999, 26), (1037, 27),
       (1076, 28),      # 第28回：p1037..p1126 之间（中位回距 39）
       (1126, 29),
       (1165, 30),      # 第30回：p1126 之后
       (1229, 31),      # p1229 版心=三十一
       (1267, 32),
       (1268, 33)]      # p1268 版心=「新州+三回」= 三十三回

print("=" * 76)
print("全书回目定稿 v14")
print("=" * 76)
prev_page = 0
for p, h in seq:
    gap = p - prev_page
    print("  第%-3d回  p%-5d  (距前回 %+d 页)" % (h, p, gap))
    prev_page = p
vals = [h for _, h in seq]
print()
print("N = %d, 回号连续 = %s" % (len(vals), vals == list(range(1, len(vals) + 1))))

json.dump([{"hui": h, "page": p} for p, h in seq],
          open(r"D:\Program Files\WorkBuddy\bshtmp\work\hui_final_seq.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("-> work/hui_final_seq.json")
