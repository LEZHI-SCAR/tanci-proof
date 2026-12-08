# -*- coding: utf-8 -*-
"""全书回号重建 —— 最终算法（不依赖目录序）。

原理
----
1. **回目起始页**：正文中「第X回」+ 紧接七字联句 的位置 = 该回第一页
   （弹词体例：回次标题独占一行，紧跟回目联句两句）
2. **回号赋值**：这些起始页按序即为第 1,2,3,...,N 回
   —— 前提是**所有**回都被检出
3. **漏检补偿**：若相邻两个检出回之间页跨度异常大，说明中间漏了回，
   用该区间内的版心回号观测投票补上
4. **版心投票**：每页版心印有该页所属回号，是最密的旁证
"""
import os, sys, re, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from hui_global import RE_HUI
import huifix

base = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\book_base.json", encoding="utf-8"))
pages = [(p["p"], p["u"]) for p in base["pages"]]
obs = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\hui_obs.json", encoding="utf-8"))

MAXH = 60
PUNCT = "，。！？、；：　 \t"


def hanlen(s):
    return len([c for c in s if c.strip() and c not in PUNCT])


def cn2int(d):
    try:
        return huifix.cn_to_int(d)
    except Exception:
        return None


# ---------- 1. 收集观测 ----------
mid_obs = {}   # page -> (idx, raw, nxt_len)
banxin = {}    # page -> [(zone, raw, value)]
for pstr, lst in obs.items():
    pno = int(pstr)
    for x in lst:
        v = cn2int(x["digits"])
        if x["zone"] == "mid":
            mid_obs.setdefault(pno, []).append((x["idx"], x["digits"], hanlen(x["nxt"])))
        else:
            banxin.setdefault(pno, []).append((x["zone"], x["digits"], v))

# ---------- 2. 回目起始页 = mid 且后接七字联句 ----------
starts = []
for pno in sorted(mid_obs):
    for idx, raw, nl in mid_obs[pno]:
        if 6 <= nl <= 8:
            starts.append({"page": pno, "idx": idx, "raw": raw})
print("检出回目起始: %d" % len(starts))
for s in starts:
    print("   p%-5d %s" % (s["page"], s["raw"]))

# ---------- 3. 计算相邻间隔，找异常 ----------
print()
print("相邻回目间隔:")
gaps = []
for i in range(1, len(starts)):
    g = starts[i]["page"] - starts[i - 1]["page"]
    gaps.append(g)
    print("   p%-5d(%s) -> p%-5d(%s)  间隔 %d 页" % (starts[i-1]["page"], starts[i-1]["raw"],
                                                   starts[i]["page"], starts[i]["raw"], g))
import statistics
med = statistics.median(gaps)
print("\n间隔中位数: %.1f  最大: %d" % (med, max(gaps)))
print("异常大间隔(>2倍中位数):")
for i, g in enumerate(gaps):
    if g > 2 * med:
        print("   p%d -> p%d  间隔 %d (中位 %.0f)  -> 疑似漏 %d 回"
              % (starts[i]["page"], starts[i+1]["page"], g, med, round(g / med) - 1))

# ---------- 4. 区间内版心投票，尝试补回漏检的回目 ----------
print()
print("=" * 78)
print("各回区间的版心回号投票")
print("=" * 78)
bounds = [s["page"] for s in starts] + [10 ** 9]
for i, s in enumerate(starts):
    lo, hi = s["page"], bounds[i + 1]
    votes = collections.Counter()
    for p in range(lo, hi):
        for zone, raw, v in banxin.get(p, []):
            if v:
                votes[v] += 1
    print("第?回  p%-5d..p%-5d  版心投票: %s" % (lo, hi - 1, dict(votes.most_common(6))))
