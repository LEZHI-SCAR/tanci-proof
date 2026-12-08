"""全书自洽重复片段对齐表 —— 纯机械、高可靠性的纠错源。

原理：
  弹词含大量反复出现的套语、人名、称谓（"姜氏夫人""九华小姐""郡主开言"）。
  同一片段在全书多处出现，若各处识别不一致，可通过多数投票确定正解。
  这是【不依赖任何外部语言模型】的可靠证据。

产出：
  frag_vote.json : 片段 -> [(候选字, 票数), ...]
"""
import json, re, os
from collections import Counter, defaultdict

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
items = json.load(open(os.path.join(BASE, "parsed.json"), encoding="utf-8"))
body = [x["text"] for x in items if x["type"] == "body"]

# 只取汉字片段
def han(s):
    return "".join(re.findall(r"[\u3400-\u9fff]", s))

lines = [(i, han(t)) for i, t in enumerate(body)]
lines = [(i, t) for i, t in lines if len(t) >= 4]

# 滑窗收集所有 N-gram（位置 -> 片段）
N = 6
pos_map = defaultdict(list)      # fragment -> [(line_idx, offset)]
for li, t in lines:
    for k in range(len(t) - N + 1):
        pos_map[t[k:k + N]].append((li, k))

print("unique %d-grams: %d" % (N, len(pos_map)))

# 只保留出现 >=2 的片段（有可能投票）
multi = {f: v for f, v in pos_map.items() if len(v) >= 2}
print("multi-occurrence fragments:", len(multi))

# 冲突检测：对同一片段的多次出现，逐位对齐投票
conflicts = []
frag_vote = {}
for f, occ in multi.items():
    if len(occ) < 2:
        continue
    # 全部出现都完全相同 -> 无需处理
    if len(set(f)) == 1:
        pass
    cols = [Counter() for _ in range(N)]
    for f2, v in multi.items():
        pass
    # 对当前片段 f，找所有与其仅一位不同的近邻片段（长度N）
    for pos in range(N):
        pass
    # 直接：对每个出现位置，记录该位置字符与全局对齐
    # 由于 f 是同一片段的字符串，各次出现本身就是同一串，无法从自身投票
    # -> 改为：收集与 f 共享 N-1 上下文的片段
frag_vote = {}
# 正确做法：建立 (prefix N-1) -> 集合 的索引，寻找变体
idx = defaultdict(Counter)      # (N-1)-gram -> Counter of next char
for li, t in lines:
    for k in range(len(t) - N + 1):
        g = t[k:k + N]
        for p in range(N):
            key = g[:p] + g[p+1:]      # 去掉第 p 位
            idx[key][g[p]] += 1

print("near-variant index size:", len(idx))

# 逐位统计：对每个 (N-1)-gram，若其下一位有多个候选，找出分歧并投票
variants = defaultdict(Counter)   # 完整N-gram -> Counter(该位候选)
report = []
for key, cnt in idx.items():
    if len(cnt) < 2:
        continue
    total = sum(cnt.values())
    if total < 2:
        continue
    top, topn = cnt.most_common(1)[0]
    if topn < total * 0.75:      # 共识不足
        continue
    for ch, n in cnt.items():
        if ch == top:
            continue
        # 找该 key 对应的完整 N-gram 变体
        for p in range(N):
            g = key[:p] + ch + key[p:]
            report.append((g, p, ch, top, n, topn))

print("variant observations:", len(report))
# 汇总为：某个 N-gram 的某一位，不同出现中出现的字符分布
agg = defaultdict(Counter)
for g, p, ch, top, n, topn in report:
    agg[(g, p)][ch] += n
    agg[(g, p)][top] += topn

print("conflicting positions:", len(agg))
out = {}
for (g, p), c in agg.items():
    if len(c) > 1:
        out.setdefault(g, {})[p] = dict(c)
json.dump(out, open(os.path.join(BASE, "frag_vote.json"), "w", encoding="utf-8"),
          ensure_ascii=False)
print("saved frag_vote.json,", len(out), "fragments with conflicts")
for g, d in list(out.items())[:12]:
    print("  ", g, d)
