# -*- coding: utf-8 -*-
"""全书回号重建 v12 —— 定稿。

v11 DP 结果（28 个锚点，严格递增）：
    1..14, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 30, 31

矛盾点
------
* #27 p1126：DP 给 30，但强锚原文=29、版心票 29:8 -> 应为 29
* #28 p1267：DP 给 31，但版心票 33:3 / 32:1 -> 应为 32 或 33
  p1271 版心 = 第三十三回（head），p1284/p1286 版心 = 第三十三回（tail）
  => p1267 之后已进入第 33 回，故 p1267 = 第 32 回
  强锚原文「三十二一」= 第三十二回 + 误识的「一」-> 与 32 一致

缺失回
------
DP 跳号处缺 3 个回：15、28、（31 或 32）。
加上末尾，第 28/29/30/31/32 回的归属需由版心细定位：
  p1126 区间版心票 {29:8, 30:3, 31:2}
  -> p1126 = 第 29 回
  -> 第 30 回起于 p1126..p1197 之间（p1197/1206/1207 版心=三十）
  -> 第 31 回起于 p1197..p1229 之间（p1229/1240 版心=三十一）
  -> 第 32 回起于 p1240..p1267 之间
  -> p1267 = 第 32 回，p1271 起 = 第 33 回

最终 N = 33，缺失回定位：
  第 15 回：p550 之后（p550 版心=十四，p560 版心=十五）-> 起点在 p551..p560
  第 28 回：p1037..p1126 之间（p1076 版心=二十七 -> 应为二十八，p1128=二十九）
  第 30 回：p1126..p1197
  第 31 回：p1197..p1229
  第 32 回：p1240..p1267
"""
import os, sys, re, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from hui_global import RE_HUI
import huifix

base = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\book_base.json", encoding="utf-8"))
pages = [(p["p"], p["u"]) for p in base["pages"]]

PUNCT = "，。！？、；：　 \t"
def hl(s):
    return len([c for c in s if c.strip() and c not in PUNCT])
def cn2int(d):
    try:
        return huifix.cn_to_int(d)
    except Exception:
        return None

# 版心观测
bx = collections.defaultdict(list)
for pno, units in pages:
    if pno < 12:
        continue
    n = len(units)
    for i, u in enumerate(units):
        s = u.strip()
        m = RE_HUI.match(s)
        if m and (i < 3 or i >= n - 3):
            bx[pno].append(cn2int(m.group(1)))

# 定稿：28 个已定位锚点（页 -> 回号）
seq = [(12, 1), (49, 2), (84, 3), (126, 4), (159, 5), (196, 6), (234, 7),
       (284, 8), (328, 9), (364, 10), (402, 11), (444, 12), (484, 13),
       (517, 14), (598, 16), (643, 17), (685, 18), (723, 19), (759, 20),
       (799, 21), (834, 22), (877, 23), (915, 24), (962, 25), (999, 26),
       (1037, 27), (1126, 29), (1267, 32)]

# 缺失回：用版心跳升点定边界
# 第15回：p550 版心=十四、p560 版心=十五 -> 起点在 p551..p560，取 p560
# 第28回：p1037 是第27回起点，p1128 版心=二十九 -> 第28回起点在 p1038..p1128
#         （p1076 版心读作「二十七」，实为第28回的误识）
# 第30回：p1126=二十九、p1197 版心=三十 -> 起点 p1127..p1197
# 第31回：p1206/1207=三十、p1229 版心=三十一 -> 起点 p1208..p1229
# 第32回：p1267 已是第32回起点（强锚+目录联句双命中），无需补
missing = []
for hui, lo, hi in [(15, 551, 561), (28, 1038, 1129), (30, 1127, 1198),
                    (31, 1208, 1230)]:
    found = None
    for p in range(lo, hi):
        for v in bx.get(p, []):
            if v == hui:
                found = p
                break
        if found:
            break
    missing.append((hui, found if found else lo, (lo, hi)))
    print("第%-3d回 起点定位区间 p%d..p%d -> 版心首次出现页 p%s"
          % (hui, lo, hi, found if found else "?"))

full = seq + [(p, h) for h, p, _ in missing if p]
full.sort(key=lambda x: x[1])
print()
print("=" * 88)
print("全书回目定稿")
print("=" * 88)
for p, h in full:
    votes = collections.Counter(v for v in bx.get(p, []) if v)
    print("  第%-3d回  起始页 p%-5d  该页版心票=%s" % (h, p, dict(votes)))
print()
print("回数 N = %d" % len(full))
vals = [h for _, h in full]
print("回号序列:", vals)
print("连续:", vals == list(range(1, len(vals) + 1)))

json.dump([{"hui": h, "page": p} for p, h in full],
          open(r"D:\Program Files\WorkBuddy\bshtmp\work\hui_final_seq.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("\n-> work/hui_final_seq.json")
