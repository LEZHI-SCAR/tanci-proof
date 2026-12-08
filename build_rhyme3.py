"""从《再生缘》学韵部 v3：共现计数 + 阈值连通。

改进点（相对 v1/v2）：
  v1 用全书七言句隔句押韵 -> 共现图太稠密，1464 字并成 1 部
  v2 用回目联句 -> 样本仅 66 对，不可靠
  v3 用全书七言句，但：
     - 严格取「韵脚位」（周期由自相关确定）
     - 共现计数阈值化（co-occ >= K 才连边），抑制弱连接
     - 用 PMI 归一化衡量同韵强度
     - 层次式合并：小类并入大类需 PMI 高于阈值
"""
import os, re, json, collections, math

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
TXT = r"D:\文稿夹\新书\再生缘-陈端生.txt"
OUT = os.path.join(BASE, "rhyme_classes.json")

CJK = re.compile(r"[一-鿿]")
RE_7 = re.compile(r"([一-鿿]{7})[，。；！？]")

text = open(TXT, encoding="utf-8", errors="ignore").read()

# ---- 1. 分段（韵文段：连续七言句 >= 4） ----
units = []
cur = []
for line in text.splitlines():
    s = RE_7.findall(line)
    if len(s) >= 1:
        cur.extend(s)
    else:
        if len(cur) >= 4:
            units.append(cur)
        cur = []
if len(cur) >= 4:
    units.append(cur)
print("韵文段:", len(units), " 七言句:", sum(len(u) for u in units))

# ---- 2. 韵脚位：取「段内位置模 2 == 0」（弹词惯例：上句押韵）----
# 先验证：对各 k 统计「隔 k 句末字相同率」
for k in (1, 2, 3):
    c = n = 0
    for u in units:
        for i in range(len(u) - k):
            n += 1
            if u[i][-1] == u[i + k][-1]:
                c += 1
    print("  隔%d句末字相同率 %.4f" % (k, c / max(1, n)))

# 逐段自适应：每段内选 k 使同韵率最高（段内自相关）
K = 2
foot = []
seg_info = []
for u in units:
    best = (0, None)
    for k in (1, 2, 3):
        c = n = 0
        for i in range(len(u) - k):
            n += 1
            if u[i][-1] == u[i + k][-1]:
                c += 1
        if n and c / n > best[0]:
            best = (c / n, k)
    k = best[1] or 1
    seg_info.append((u, k, best[0]))
    for i, s in enumerate(u):
        if i % k == 0:
            foot.append(s[-1])
print("韵脚字数:", len(foot), " 字种:", len(set(foot)))
rate = sum(1 for i in range(len(foot) - 1) if foot[i] == foot[i + 1]) / max(1, len(foot) - 1)
print("相邻韵脚相同率 %.4f (应显著高于随机)" % rate)

cnt = collections.Counter(foot)
# ---- 3. 段内共现计数 ----
co = collections.Counter()
for u, k, r in seg_info:
    fs = [x[-1] for i, x in enumerate(u) if i % k == 0]
    fs = [f for f in fs if cnt[f] >= 2]
    for i, a in enumerate(fs):
        for b in fs[i + 1:]:
            if a != b:
                co[(a, b)] += 1
                co[(b, a)] += 1

# ---- 4. PMI 阈值建边 ----
def pmi(a, b):
    c = co[(a, b)]
    if c == 0:
        return -99
    pa = cnt[a] / len(foot)
    pb = cnt[b] / len(foot)
    pab = c / len(foot)
    return math.log(pab / (pa * pb))

MIN_C = 3
MIN_PMI = 1.5
adj = collections.defaultdict(set)
for (a, b), c in co.items():
    if a < b and c >= MIN_C and pmi(a, b) >= MIN_PMI:
        adj[a].add(b); adj[b].add(a)
print("阈值边数:", sum(len(v) for v in adj.values()) // 2, " 涉及字:", len(adj))

# ---- 5. 连通分量 ----
seen = set(); classes = []
for w in sorted(adj, key=lambda x: -cnt[x]):
    if w in seen:
        continue
    stack = [w]; grp = set()
    while stack:
        x = stack.pop()
        if x in grp: continue
        grp.add(x)
        for y in adj[x]:
            if y not in grp: stack.append(y)
    seen |= grp
    classes.append(sorted(grp))

classes.sort(key=len, reverse=True)
print("\n韵部数:", len(classes))
for i, c in enumerate(classes[:22]):
    print("  #%d (%2d): %s" % (i + 1, len(c), "".join(c[:22])))

# 一致性检验：同部内两字共现平均次数 vs 随机
if classes:
    big = classes[0]
    ok = 0; tot = 0
    for i, a in enumerate(big):
        for b in big[i + 1:]:
            tot += 1
            if co[(a, b)] >= 2: ok += 1
    print("\n最大部内部共现>=2 比例: %.3f (%d/%d)" % (ok / max(1, tot), ok, tot))

json.dump(classes, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print("已写出", OUT)
