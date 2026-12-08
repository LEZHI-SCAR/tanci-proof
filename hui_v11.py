# -*- coding: utf-8 -*-
"""全书回号重建 v11 —— 统一求解（最终版）。

证据汇总
--------
E1 强锚（正文「第X回」+七字联句）：24 个位置，原文回号多数正确
E2 目录联句锚：4 个额外位置（p799/p877/p915/p999）
E3 版心观测：88 条，给出每页所属回号（含噪声）
E4 目录 OCR 标题：24 个，但序号跳号乱序（不可直接用）

最终模型
--------
全书回数 N = 33（由版心最大观测「三十三」+ 末尾单调性确定）
每个回 r ∈ [1..33] 有一个起始页 start(r)，严格递增。

求解
----
1. 用 E1/E2 得 28 个 (页, 候选回号) 观测
2. 用 E3 在每页给出「该页属于第几回」的软约束
3. DP：在候选观测点序列上赋回号，要求严格递增且与 E1 原文 / E3 票尽量一致
4. 对 E1/E2 都未覆盖的回（15,17,28,30,31,32），用 E3 的「跳升点」定边界
"""
import os, sys, re, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from hui_global import RE_HUI
import huifix

base = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\book_base.json", encoding="utf-8"))
pages = [(p["p"], p["u"]) for p in base["pages"]]
merged = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\hui_merged.json", encoding="utf-8"))

PUNCT = "，。！？、；：　 \t"
def hl(s):
    return len([c for c in s if c.strip() and c not in PUNCT])
def cn2int(d):
    try:
        return huifix.cn_to_int(d)
    except Exception:
        return None

# ---- E1 强锚原文 ----
strong_raw = {}
for pno, units in pages:
    if pno < 12:
        continue
    n = len(units)
    for i, u in enumerate(units):
        if i < 3 or i >= n - 3:
            continue
        s = u.strip()
        m = RE_HUI.match(s)
        if m:
            nxt = units[i + 1].strip() if i + 1 < n else ""
            if 6 <= hl(nxt) <= 8:
                strong_raw[pno] = cn2int(m.group(1))

# ---- E3 版心 ----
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

# ---- 28 个锚点，标注来源 ----
anchor_obs = []
for i, m in enumerate(merged):
    p = m["page"]
    anchor_obs.append({"page": p, "src": m["src"], "strong": strong_raw.get(p)})

# ---- E1 原文修正 ----
# 已知错误：p49 强锚原文=1，但版心票 {3:1, 2:1} 且目录 blk1 OCR 标题=第二回 -> 应为 2
# p126 原文=4 -> 4 正确
# 用「强锚原文 + 版心邻近票 + 单调性」定值
N = 33
INF = float("inf")

# 候选值集合：原文及其形近变体
def variants(v, lo=1, hi=N):
    if v is None:
        return list(range(lo, hi + 1))
    out = set()
    for d in (0, 1, -1, 2, -2, 10, -10, 11, -11):
        if lo <= v + d <= hi:
            out.add(v + d)
    return sorted(out)

# 版心票（区间内）
bounds = [a["page"] for a in anchor_obs] + [10 ** 9]
for i, a in enumerate(anchor_obs):
    lo, hi = a["page"], bounds[i + 1]
    votes = collections.Counter()
    for p in range(lo, hi):
        for v in bx.get(p, []):
            if v and 1 <= v <= N:
                votes[v] += 1
    a["votes"] = dict(votes)
    a["v"] = a["strong"]

print("=" * 92)
print("锚点原始值 + 区间版心票")
print("=" * 92)
for i, a in enumerate(anchor_obs):
    print("  #%-3d p%-5d %-6s 强锚=%-5s 版心票=%s"
          % (i + 1, a["page"], a["src"], a["strong"], str(a["votes"])))

# ---- DP：严格递增，代价 = 与强锚原文不符 + 与版心票不符 ----
cands = []
for a in anchor_obs:
    vs = variants(a["strong"])
    cands.append(vs)

n = len(anchor_obs)
dp = [dict() for _ in range(n)]
bk = [dict() for _ in range(n)]
for i in range(n):
    a = anchor_obs[i]
    votes = a["votes"]
    for v in cands[i]:
        cost = 0.0
        if a["strong"] is not None and v != a["strong"]:
            cost += 2.0
        # 版心票加权（票数越多越可信）
        for vv, c in votes.items():
            if abs(vv - v) <= 1:
                cost -= 0.8 * c
        if i == 0:
            dp[0][v] = cost
            bk[0][v] = None
        else:
            best = INF; bestp = None
            for p, sc in dp[i - 1].items():
                if p >= v:
                    continue
                c2 = sc + cost
                if v - p > 1:
                    c2 += 1.5 * min(v - p - 1, 5)     # 跳号惩罚
                else:
                    c2 -= 0.6                          # 连续奖励
                if c2 < best:
                    best = c2; bestp = p
            if bestp is not None:
                dp[i][v] = best; bk[i][v] = bestp
if not dp[n - 1]:
    print("DP 无解！"); sys.exit(1)
end = min(dp[n - 1], key=lambda k: dp[n - 1][k])
seq = [0] * n
cur = end
for i in range(n - 1, -1, -1):
    seq[i] = cur; cur = bk[i][cur]

print()
print("=" * 92)
print("DP 求解结果")
print("=" * 92)
for i, a in enumerate(anchor_obs):
    flag = ""
    if a["strong"] is not None and seq[i] != a["strong"]:
        flag = "  (强锚原文=%s)" % a["strong"]
    print("  #%-3d p%-5d -> 第%-3d回%s" % (i + 1, a["page"], seq[i], flag))
print()
print("序列:", seq)
print("严格递增:", all(seq[i] < seq[i + 1] for i in range(len(seq) - 1)))
gaps = [(seq[i], seq[i + 1]) for i in range(len(seq) - 1) if seq[i + 1] > seq[i] + 1]
print("跳号:", gaps)
json.dump([{"page": a["page"], "hui": seq[i], "src": a["src"], "strong": a["strong"]}
           for i, a in enumerate(anchor_obs)],
          open(r"D:\Program Files\WorkBuddy\bshtmp\work\hui_dp.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
