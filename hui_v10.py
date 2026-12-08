# -*- coding: utf-8 -*-
"""全书回号重建 v10 —— 用版心投票反推真实回号（最终版）。

v9 结论
-------
归并得 28 个回目位置，序号与版心票大体吻合，但 4 处冲突：
  #15 锚点原文16 / 版心票16  -> 真实 16（说明 #14 与 #15 之间漏了第15回）
  #16 锚点原文17             -> 真实 17
  #24 锚点原文25 / 版心25     -> 真实 25
  #25 锚点原文26 / 版心26     -> 真实 26
  #27 锚点原文29 / 版心29x8   -> 真实 29
  #28 锚点原文31 / 版心33     -> 真实 33

可见「锚点原文回号」比「归并序号」更可信，因为原文 OCR 值只在少数几处错。
=> 最终回号 = 锚点原文回号（用强锚的原文；仅目录联句锚用归并序号插值）

但 p1267 锚点原文是「三十三」(三十二一 -> 31? 实为 OCR 乱)。
用版心票 p1267.. 区间 = {33:3, 32:1} -> 应为 33。

最终算法
--------
对每个回目位置 i：
  1. 取强锚原文回号 v_strong（若有）
  2. 取该区间版心投票最高票 v_banxin（限 |v - 区间位置| 合理的）
  3. 融合：优先 v_strong；若 v_strong 与 v_banxin 冲突且版心票数 >= 2，用 v_banxin
  4. 全局单调性校验，必要时平滑
"""
import os, sys, re, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from hui_global import RE_HUI
import huifix

base = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\book_base.json", encoding="utf-8"))
pages = [(p["p"], p["u"]) for p in base["pages"]]
merged = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\hui_merged.json", encoding="utf-8"))

PUNCT = "，。！？、；：　 \t"
def hanlen(s):
    return len([c for c in s if c.strip() and c not in PUNCT])
def cn2int(d):
    try:
        return huifix.cn_to_int(d)
    except Exception:
        return None

# 版心观测 + 强锚原文
bx = collections.defaultdict(list)
strong_raw = {}
for pno, units in pages:
    if pno < 12:
        continue
    n = len(units)
    for i, u in enumerate(units):
        s = u.strip()
        m = RE_HUI.match(s)
        if not m:
            continue
        if i < 3 or i >= n - 3:
            bx[pno].append(cn2int(m.group(1)))
        else:
            nxt = units[i + 1].strip() if i + 1 < n else ""
            if 6 <= hanlen(nxt) <= 8:
                strong_raw[pno] = cn2int(m.group(1))

bounds = [m["page"] for m in merged] + [10 ** 9]
rows = []
for i, m in enumerate(merged):
    lo, hi = m["page"], bounds[i + 1]
    votes = collections.Counter()
    for p in range(lo, hi):
        for v in bx.get(p, []):
            if v:
                votes[v] += 1
    sv = strong_raw.get(m["page"])
    rows.append({"i": i + 1, "page": m["page"], "src": m["src"], "strong": sv,
                 "votes": dict(votes)})

print("=" * 96)
print("逐回融合判定")
print("=" * 96)
print("%-4s %-7s %-6s %-7s %-34s %s" % ("序", "页", "源", "强锚值", "版心票", "判定"))

out = []
for r in rows:
    sv = r["strong"]
    votes = r["votes"]
    vc = collections.Counter(votes)
    # 版心票中与强锚值接近的（允许 +-1 的 OCR 误识）
    cand = None
    if sv:
        near = {v: c for v, c in votes.items() if abs(v - sv) <= 2}
        if near:
            cand = max(near, key=lambda v: near[v])
    # 若强锚缺失，用归并序号
    if sv is None:
        sv2 = r["i"]
    else:
        sv2 = cand if cand is not None else sv
    r["final"] = sv2
    print("%-4d p%-7d %-6s %-7s %-34s -> 第%d回"
          % (r["i"], r["page"], r["src"], strong_raw.get(r["page"], "-"),
             str(dict(vc.most_common(4))), sv2))
    out.append(r)

print()
vals = [r["final"] for r in out]
print("序列:", vals)
print("严格递增:", all(vals[i] < vals[i + 1] for i in range(len(vals) - 1)))
bad = [(i, vals[i], vals[i + 1]) for i in range(len(vals) - 1) if vals[i] >= vals[i + 1]]
print("违例:", bad)
gaps = [(vals[i], vals[i + 1]) for i in range(len(vals) - 1) if vals[i + 1] > vals[i] + 1]
print("跳号:", gaps)
