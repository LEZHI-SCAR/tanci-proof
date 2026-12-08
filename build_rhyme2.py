"""从《再生缘》回目联句学习韵部（高精度样本）。

理由：
  弹词回目是严格对仗的偶句（如「奉聯露權充小婢 / 南北關雙雙得意」），
  上联末字与下联末字必押韵 —— 这是最干净、最可靠的韵部样本。
  比全书七言句的隔句押韵噪声小得多。

流程：
  1. 从《再生缘》文本中抽出回目联句（相邻两句字数相同、构成对仗）
  2. 取每对的上句末字 a、下句末字 b，记录 a~b 同韵
  3. 用连通分量把同韵字聚成韵部
输出：rhyme_classes.json
"""
import os, re, json, collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUT = os.path.join(BASE, "rhyme_classes.json")

FILES = [
    r"D:\文稿夹\新书\再生缘-陈端生.txt",
    r"D:\文稿夹\新书\荣耀笔记-20261002-230532-txt-多文件\0198、再生缘.txt",
]
CJK = re.compile(r"[一-鿿]")

def lines_of(p):
    try:
        return open(p, encoding="utf-8", errors="ignore").read().splitlines()
    except Exception:
        return []

pairs = []
for p in FILES:
    if not os.path.exists(p):
        print("跳过", p); continue
    ls = lines_of(p)
    for i in range(len(ls) - 1):
        a = CJK.findall(ls[i])
        b = CJK.findall(ls[i + 1])
        if not a or not b:
            continue
        if len(a) != len(b):
            continue
        if not (7 <= len(a) <= 12):
            continue
        # 对仗判定：两联字数相同且末字不同（同字不算对仗）
        if a[-1] == b[-1]:
            continue
        pairs.append((a[-1], b[-1]))
    print("%s -> 累计对 %d" % (os.path.basename(p), len(pairs)))

print("回目对句数:", len(pairs))
if not pairs:
    raise SystemExit("无样本")

# ---- 连通分量聚类 ----
adj = collections.defaultdict(set)
for a, b in pairs:
    adj[a].add(b)
    adj[b].add(a)

seen = set()
classes = []
for w in adj:
    if w in seen:
        continue
    stack = [w]
    grp = set()
    while stack:
        x = stack.pop()
        if x in grp:
            continue
        grp.add(x)
        for y in adj[x]:
            if y not in grp:
                stack.append(y)
    seen |= grp
    classes.append(grp)

# 合并：若 A 中有字与 B 中有字相邻（跨类边），合并
parent = {i: i for i in range(len(classes))}
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra
cls_of = {}
for i, c in enumerate(classes):
    for w in c:
        cls_of[w] = i
for a, b in pairs:
    if a in cls_of and b in cls_of:
        union(cls_of[a], cls_of[b])

merged = collections.defaultdict(set)
for i, c in enumerate(classes):
    merged[find(i)] |= c
final = sorted((sorted(c) for c in merged.values()), key=len, reverse=True)

print("韵部数:", len(final))
for i, c in enumerate(final[:25]):
    print("  #%d (%d): %s" % (i + 1, len(c), "".join(c[:24])))

json.dump(final, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print("已写出", OUT, len(final), "部")
