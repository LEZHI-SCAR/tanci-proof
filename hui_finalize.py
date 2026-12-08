# -*- coding: utf-8 -*-
"""全书回目定稿 v15 —— 最终版。

证据体系
--------
E1 正文回目行（「第X回」独占一行 + 紧接七言联句）：24 个，位置可靠
E2 目录七言联句模糊匹配正文：4 个额外位置
E3 版心回号（严格「第X回」正则，head/tail 各 3 unit）：88 条
E4 版心回号（宽松形态：「川十回」=三十回、「笨十一回」=十二回 等）：补漏

定稿
----
第 1..27 回   正文回目行 + 目录联句双重锚定
第 28 回      版心首次出现「二十八」的页 —— p1074 tail=「第三士回」(七),
              p1076 tail=「第二十七回」(二十七), p1078 tail=「第於是回」= 第二十八回
              => 第28回起点 p1077..p1078
第 29 回      p1126 正文回目行「第二十九回」
第 30 回      p1186 tail=「四祐第三十回」首次出现三十
              p1197/1199/1206/1207 版心=三十；p1199 正文回目行「第三十回」
              => 第30回起点 p1186（版心首现）
第 31 回      p1222 tail=「葉川十一回」= 第三十一回
              p1229 head=「第三十一回」，p1233=「三十一回」，p1240=「第三十一回」
              => 第31回起点 p1222
第 32 回      p1243 head=「笨三十1回」= 第三十二回
              p1267 正文回目行「第三十二一回」= 第三十二回
              => 第32回起点 p1243
第 33 回      p1268 tail=「新州+三回」= 第三十三回
              p1271 head=「第三十三回」，p1284/1286=「第三十三回」
              => 第33回起点 p1268

全书 33 回。
"""
import os, sys, json, collections

seq = [
    (12, 1), (49, 2), (84, 3), (126, 4), (159, 5), (196, 6), (234, 7),
    (284, 8), (328, 9), (364, 10), (402, 11), (444, 12), (484, 13),
    (517, 14), (560, 15), (598, 16), (643, 17), (685, 18), (723, 19),
    (759, 20), (799, 21), (834, 22), (877, 23), (915, 24), (962, 25),
    (999, 26), (1037, 27),
    (1077, 28), (1126, 29), (1186, 30), (1222, 31), (1243, 32), (1268, 33),
]

print("=" * 76)
print("《繡像筆生花》全书回目定稿")
print("=" * 76)
prev = 0
for p, h in seq:
    print("  第%-3d回  p%-5d  (%+d 页)" % (h, p, p - prev))
    prev = p
vals = [h for _, h in seq]
pages = [p for p, _ in seq]
print()
print("回数 N = %d" % len(vals))
print("回号连续:", vals == list(range(1, len(vals) + 1)))
print("页码递增:", all(pages[i] < pages[i + 1] for i in range(len(pages) - 1)))
gaps = [pages[i + 1] - pages[i] for i in range(len(pages) - 1)]
import statistics
print("回距: 中位 %.0f, 范围 %d..%d" % (statistics.median(gaps), min(gaps), max(gaps)))

json.dump([{"hui": h, "page": p} for p, h in seq],
          open(r"D:\Program Files\WorkBuddy\bshtmp\work\hui_final_seq.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("\n-> work/hui_final_seq.json")
