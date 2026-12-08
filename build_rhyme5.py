"""从《再生缘》学韵部 v5 —— 互斥聚类（连通分量会导致全并成 1 部）。

问题诊断：
  韵文段内通篇押韵 -> 段内任意两末字共现 -> 连通分量必然把全字表连成 1 部。
  必须用「互斥」聚类：每字只归入一个韵部。

算法（谱聚类简化版 / 贪心种子扩展）：
  1. 词 = 韵脚字，权 = 出现次数（>= MIN_FREQ 保留）
  2. 相似度 = 共现计数（PMI 归一化）
  3. 贪心：从最高频字开始成部，反复吸纳与部内成员平均相似度最高的字，
     直到新增成员的平均相似度低于阈值
  4. 重复直到所有字归类
输出：rhyme_classes.json
"""
import os, re, json, collections, math

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
TXT = r"D:\文稿夹\新书\再生缘-陈端生.txt"
OUT = os.path.join(BASE, "rhyme_classes.json")

CJK = re.compile(r"[一-鿿]")
SENT = re.compile(r"([^　\n]{2,60}?)([，。！？])")

text = open(TXT, encoding="utf-8", errors="ignore").read()
k = text.find("第一回　东斗君云霄被谪")
if k > 0:
    text = text[k:]
paras = [p for p in text.split("\n") if p.startswith("　")]

verse_paras = []
for p in paras:
    sents = [CJK.findall(s) for s, _ in SENT.findall(p)]
    sents = [s for s in sents if s]
    if len(sents) < 4:
        continue
    lens = collections.Counter(len(s) for s in sents)
    if lens.most_common(1)[0][1] / len(sents) > 0.85:
        verse_paras.append(sents)
print("韵文段:", len(verse_paras), " 句:", sum(len(v) for v in verse_paras))

co = collections.Counter()
node_cnt = collections.Counter()
for sents in verse_paras:
    lasts = [s[-1] for s in sents]
    for a in lasts:
        node_cnt[a] += 1
    for i, a in enumerate(lasts):
        for b in lasts[i + 1:]:
            if a != b:
                co[(a, b)] += 1
                co[(b, a)] += 1

MIN_FREQ = 3
words = [w for w, c in node_cnt.items() if c >= MIN_FREQ]
print("韵脚字(频次>=%d): %d" % (MIN_FREQ, len(words)))

N = sum(node_cnt[w] for w in words)
sim = {}
for a in words:
    for b in words:
        if a >= b:
            continue
        c = co[(a, b)]
        if c == 0:
            continue
        pa = node_cnt[a] / N
        pb = node_cnt[b] / N
        p = math.log((c / N) / (pa * pb) + 1e-12)
        if p > 0:
            sim[(a, b)] = p
            sim[(b, a)] = p
print("正相似对:", len(sim) // 2)

# ---- 贪心互斥聚类 ----
THRESH = 1.2
assigned = {}
classes = []
for seed in sorted(words, key=lambda w: -node_cnt[w]):
    if seed in assigned:
        continue
    grp = {seed}
    changed = True
    while changed:
        changed = False
        # 候选评分：与组内成员的相似度均值
        scores = collections.defaultdict(float)
        cn = collections.Counter()
        for (a, b), v in sim.items():
            if a in grp and b not in grp and b not in assigned:
                scores[b] += v
                cn[b] += 1
            elif b in grp and a not in grp and a not in assigned:
                scores[a] += v
                cn[a] += 1
        if not scores:
            break
        best = max(scores, key=lambda x: scores[x] / cn[x])
        avg = scores[best] / cn[best]
        if avg >= THRESH:
            grp.add(best)
            changed = True
    for w in grp:
        assigned[w] = len(classes)
    classes.append(sorted(grp))

classes.sort(key=len, reverse=True)
print("\n韵部数:", len(classes))
for i, c in enumerate(classes[:20]):
    print("  #%d (%2d): %s" % (i + 1, len(c), "".join(c[:20])))

# 自检：部内平均 PMI vs 随机对
import random
random.seed(1)
for i in range(min(4, len(classes))):
    c = classes[i]
    if len(c) < 3:
        continue
    tot = ok = 0
    for j, a in enumerate(c):
        for b in c[j + 1:]:
            tot += 1
            if sim.get((a, b), -99) > 0: ok += 1
    print("  部#%d 内正相似对比例 %.2f (%d/%d)" % (i + 1, ok / max(1, tot), ok, tot))

json.dump(classes, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print("已写出", OUT)
