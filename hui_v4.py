# -*- coding: utf-8 -*-
"""全书回号重建 v4：卷次 + 回号 双单调约束。

版心 = [书名][卷次][回号]（页尾）或 [回号][卷次][书名]（页首）
卷次共 4 卷（捲一~捲四），实测最高卷「捲四」出现在 p965 之后。

约束
----
C1 版心回号沿页序**单调不减**
C2 同一卷内回号单调递增，卷界处回号也递增
C3 正文回目行（后接七字联句）= 该回起始页，**硬锚点**
C4 回号在卷内连续

做法
----
把全书切成若干「回」，每回 = 一个页区间。
- 强锚点给出 24 个区间起点（首 12 回左右）
- 版心观测给每个区间提供回号投票
- 区间内回号一致（版心回号即该页所属回）
- 用「卷次单调 + 回号单调」的 DP 在区间内确定唯一回号
"""
import os, sys, re, json, collections, statistics
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from hui_global import RE_HUI
import huifix

base = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\book_base.json", encoding="utf-8"))
pages = [(p["p"], p["u"]) for p in base["pages"]]

MAXH = 60
PUNCT = "，。！？、；：　 \t"
RE_JUAN = re.compile(r"^捲?([0-9一二三四五六七八九十]+)[捲卷]?$")
RE_HUI = re.compile(r"^第([0-9一二三四五六七八九十百零两]+)回")
JUAN_DIGIT_FIX = {"壹": "一", "貳": "二", "參": "三", "肆": "四", "伍": "五",
                  "陸": "六", "柒": "七", "捌": "八", "玖": "九"}


def hanlen(s):
    return len([c for c in s if c.strip() and c not in PUNCT])


def cn2int(d):
    d = "".join(JUAN_DIGIT_FIX.get(c, c) for c in d)
    try:
        return huifix.cn_to_int(d)
    except Exception:
        return None


# ---------- 提取版心三元组 ----------
obs = []
mid = []
for pno, units in pages:
    if pno < 12:
        continue
    n = len(units)
    for zone, grp in (("head", [u.strip() for u in units[:3]]),
                       ("tail", [u.strip() for u in units[-3:]])):
        hui = ju = None
        for t in grp:
            m = RE_HUI.match(t)
            if m and hui is None:
                hui = (m.group(1), cn2int(m.group(1)), t)
            mj = RE_JUAN.match(t)
            if mj and ju is None and cn2int(mj.group(1)):
                ju = (mj.group(1), cn2int(mj.group(1)), t)
        if hui:
            obs.append({"page": pno, "zone": zone, "raw": hui[0], "v": hui[1],
                        "text": hui[2], "juan": ju[1] if ju else None,
                        "juan_text": ju[2] if ju else None})
    for i, u in enumerate(units):
        if i < 3 or i >= n - 3:
            continue
        s = u.strip()
        m = RE_HUI.match(s)
        if m:
            nxt = units[i + 1].strip() if i + 1 < n else ""
            mid.append({"page": pno, "idx": i, "raw": m.group(1),
                        "v": cn2int(m.group(1)), "nxtlen": hanlen(nxt)})

obs.sort(key=lambda r: r["page"])
strong = sorted([t for t in mid if 6 <= t["nxtlen"] <= 8], key=lambda t: t["page"])

print("版心回号观测 %d 条 / 正文强锚点 %d 个" % (len(obs), len(strong)))
print()
print("=" * 80)
print("版心观测详表（页 / 卷 / 回号）")
print("=" * 80)
for r in obs:
    print("  p%-5d %-5s 卷=%-4s 回号原文=%-10s 值=%s"
          % (r["page"], r["zone"], r["juan_text"] or "-", r["raw"], r["v"]))

print()
print("=" * 80)
print("卷次 -> 页范围 / 回号范围")
print("=" * 80)
byj = collections.defaultdict(list)
for r in obs:
    if r["juan"]:
        byj[r["juan"]].append(r)
for j in sorted(byj):
    lst = byj[j]
    ps = [x["page"] for x in lst]
    vs = [x["v"] for x in lst if x["v"]]
    print("  卷%d: 页 %d..%d (n=%d)  回号观测 %s"
          % (j, min(ps), max(ps), len(ps), sorted(set(vs))))
