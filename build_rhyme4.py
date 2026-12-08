"""从《再生缘》学韵部 v4 —— 以「韵文段」为单位。

关键认识（读原文后修正）：
  弹词韵文整段连排，段内**通篇押韵**（同一部，非同字）。
  韵文段与说白以全角缩进「　　」分隔；段内句子用「，」分隔、末句用「。」。

流程：
  1. 切出「　　」缩进的段落
  2. 段内句子若几乎都是 7 字（或整段等长）-> 判为韵文段
  3. 韵文段内所有句末字必同韵 -> 构成强同韵约束
  4. 用「段内共现 = 同韵」的二部图 + 极大似然聚类得到韵部
输出：rhyme_classes.json
"""
import os, re, json, collections, math

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
TXT = r"D:\文稿夹\新书\再生缘-陈端生.txt"
OUT = os.path.join(BASE, "rhyme_classes.json")

CJK = re.compile(r"[一-鿿]")
SENT = re.compile(r"([^　\n]{2,60}?)([，。！？])")

text = open(TXT, encoding="utf-8", errors="ignore").read()
# 只取正文部分（跳过回目表）
k = text.find("第一回　东斗君云霄被谪")
if k > 0:
    text = text[k:]

paras = [p for p in text.split("\n") if p.startswith("　")]
print("缩进段数:", len(paras))

verse_paras = []
for p in paras:
    sents = [CJK.findall(s) for s, _ in SENT.findall(p)]
    sents = [s for s in sents if s]
    if len(sents) < 4:
        continue
    lens = collections.Counter(len(s) for s in sents)
    if lens.most_common(1)[0][1] / len(sents) > 0.85:      # 句长一致
        verse_paras.append(sents)
print("韵文段:", len(verse_paras), " 句:", sum(len(v) for v in verse_paras))

if not verse_paras:
    raise SystemExit("未找到韵文段")

# ---- 段内末字强同韵 ----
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

print("韵脚字种:", len(node_cnt))
print("top:", node_cnt.most_common(15))

# ---- 图聚类：共现 >= 2 且 PMI 足够 ----
N = sum(node_cnt.values())
def pmi(a, b):
    c = co[(a, b)]
    if c == 0:
        return -99
    pa = node_cnt[a] / N
    pb = node_cnt[b] / N
    return math.log((c / N) / (pa * pb))

MIN_C, MIN_PMI = 2, 0.8
adj = collections.defaultdict(set)
for (a, b), c in co.items():
    if a < b and c >= MIN_C and pmi(a, b) >= MIN_PMI:
        adj[a].add(b); adj[b].add(a)
print("边:", sum(len(v) for v in adj.values()) // 2)

seen = set(); classes = []
for w in sorted(adj, key=lambda x: -node_cnt[x]):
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
for i, c in enumerate(classes[:20]):
    print("  #%d (%2d): %s" % (i + 1, len(c), "".join(c[:20])))

# ---- 自检：随机抽 3 个韵部，看内部两两共现 ----
if len(classes) >= 3:
    import random
    random.seed(0)
    for i in random.sample(range(min(len(classes), 8)), 3):
        c = classes[i]
        tot = ok = 0
        for j, a in enumerate(c):
            for b in c[j + 1:]:
                tot += 1
                if co[(a, b)] >= 2: ok += 1
        print("  部#%d 内部共现>=2: %.2f (%d/%d)" % (i + 1, ok / max(1, tot), ok, tot))

json.dump(classes, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print("已写出", OUT)
