"""从《再生缘》学韵部：用七言韵文的偶数句末字聚类。

弹词（七言韵文）按《再生缘》体例：
  第 1 句押平声韵，第 2 句不押（衬字），第 3 句再押……
  即「隔句押韵」，同韵脚字数远多于不同韵脚字数。

做法（无监督，无需韵书）：
  1. 取全部七言句，按其在韵文段落中的位置标记「韵脚位 / 非韵脚位」
  2. 只用「韵脚位」的末字做统计
  3. 用 co-occurrence（同段共现）建立字与「韵脚字组」的二部图
  4. 谱聚类 / 贪心合并得到韵部

输出：rhyme_classes.json { 韵部号: [代表字...] }
"""
import os, re, json, collections, sys

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
TXT = r"D:\文稿夹\新书\再生缘-陈端生.txt"
OUT = os.path.join(BASE, "rhyme_classes.json")

CJK = re.compile(r"[一-鿿]")
# 七言句：句末标点前正好 7 个汉字
RE_7 = re.compile(r"([一-鿿]{7})[，。；！？]")

text = open(TXT, encoding="utf-8", errors="ignore").read()
sent = RE_7.findall(text)
print("七言句:", len(sent))

# 判定韵脚位：弹词隔句押韵。用自相关找周期
# 做法：对每个句位置 i，统计 last(sent[i]) 与 last(sent[i+k]) 相同的比例，k=2,4,6...
pos_same = collections.defaultdict(lambda: collections.Counter())
for k in (1, 2, 3, 4):
    c = 0
    n = 0
    for i in range(len(sent) - k):
        if sent[i][-1] == sent[i + k][-1]:
            c += 1
        n += 1
    pos_same[k] = c / max(1, n)
    print("  滞后%d 末字相同率 %.4f" % (k, c / max(1, n)))

# 韵脚位：取与滞后2 相同率最高的奇偶类
best_k = max(pos_same, key=lambda k: pos_same[k])
print("推定押韵周期 k =", best_k)

# 韵脚位 = 段内位置 % k == 0 的句子（段落边界要重置）
# 先按空行/标点粗分段
paras = re.split(r"\n\s*\n", text)
verse_paras = []
for p in paras:
    s = RE_7.findall(p)
    if len(s) >= 4:
        verse_paras.append(s)
print("韵文段:", len(verse_paras))

foot = []
for s in verse_paras:
    for i, sent_ in enumerate(s):
        if i % best_k == 0:
            foot.append(sent_[-1])
print("韵脚字数:", len(foot), " 字种:", len(set(foot)))

cnt = collections.Counter(foot)
print("最高频韵脚:", cnt.most_common(25))

# ---- 二部图聚类 ----
# 同一段内共现的韵脚字互相连接
adj = collections.defaultdict(set)
for s in verse_paras:
    fs = [x[-1] for i, x in enumerate(s) if i % best_k == 0]
    for a in fs:
        for b in fs:
            if a != b:
                adj[a].add(b)

# 贪心：取高频字为种子，吸收所有与其共现的字
visited = set()
classes = []
seeds = [w for w, c in cnt.most_common()]
for seed in seeds:
    if seed in visited or cnt[seed] < 3:
        continue
    grp = {seed}
    # 迭代吸收
    changed = True
    while changed:
        changed = False
        for w in list(grp):
            for x in adj.get(w, ()):
                if x not in grp and cnt.get(x, 0) >= 2:
                    grp.add(x); changed = True
    if len(grp) < 2:
        continue
    visited |= grp
    classes.append(sorted(grp))

classes.sort(key=len, reverse=True)
print("\n韵部数:", len(classes))
for i, c in enumerate(classes[:20]):
    print("  #%d (%d字): %s" % (i + 1, len(c), "".join(c[:20])))

json.dump(classes, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print("已写出", OUT)
