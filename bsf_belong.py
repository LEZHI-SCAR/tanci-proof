# -*- coding: utf-8 -*-
"""确定机械校对版目录行 -> 回次 的映射。

原理：目录联句行在正文中必然出现在**该回的回目联句位置**，
     即紧跟在该回「回号行」之后。
     因此：目录行匹配到的正文行 B，其最近的前置回号行 P 的回次 = 该目录行的回次。
再叠加：目录中少数行自带回号（如行45「第二十入回乞恩」）作为强证据。
"""
import re, io, json
from collections import defaultdict

FINAL = r"D:\文稿夹\新书\繡像筆生花-機械校對版.txt"
HL = re.compile(r"^\s*第\s*([0-9一二三四五六七八九十百千零〇两兩]{1,8})\s*[回回]")
PUNCT = re.compile(r"[，。、；：？！「」『』《》〈〉…—·\s,.;:?!\"'()（）\[\]【】　]")

def sp(s): return PUNCT.sub("", s)
def dice(a, b):
    A, B = set(a), set(b)
    if not A or not B: return 0.0
    return 2.0 * len(A & B) / (len(A) + len(B))

D = {'零':0,'〇':0,'一':1,'二':2,'三':3,'四':4,'五':5,'六':6,'七':7,'八':8,'九':9}
def cv(s):
    if s.isdigit(): return int(s)
    if s == '十': return 10
    if s.count('十') == 1:
        a,b = s.split('十'); return (D.get(a,1) if a else 1)*10 + D.get(b,0)
    return D.get(s, 0)

fin = io.open(FINAL, encoding="utf-8").read().split("\n")
body = next(i for i, ln in enumerate(fin) if HL.match(ln.strip()))

# 全文（正文区）所有行都能作为匹配目标
clean = [sp(fin[i]) for i in range(body, len(fin))]
inv = defaultdict(list)
for k, c in enumerate(clean):
    for ch in set(c):
        inv[ch].append(k)

def best_in_any(q, thr=0.50):
    if len(q) < 5: return None
    need = set(q)
    cand = defaultdict(int)
    for ch in need:
        for k in inv.get(ch, ()): cand[k] += 1
    t = max(2, int(len(need) * 0.5))
    best = None
    for k, cnt in cand.items():
        if cnt < t: continue
        c = clean[k]
        for w in (len(q), len(q)-1, len(q)+1, len(q)+2):
            if w < 4 or w > len(c): continue
            for s in range(0, len(c)-w+1):
                sc = dice(q, c[s:s+w])
                if sc >= thr and (best is None or sc > best[0]):
                    best = (round(sc,3), k + body, c[s:s+w])
    return best

# 回号行
hui = {}
for i in range(body, len(fin)):
    m = HL.match(fin[i].strip())
    if m:
        n = cv(m.group(1))
        if 1 <= n <= 32:
            hui.setdefault(n, i)
hui_pos = sorted(hui.items(), key=lambda kv: kv[1])

def preceding_hui(line):
    prev = None
    for n, p in hui_pos:
        if p < line: prev = (n, p)
        else: break
    return prev

print("=== 目录行 -> 正文位置 -> 回次归属 ===")
rows = []
for i in range(21, 72):
    s = fin[i].strip()
    if not s: continue
    m = HL.match(s)
    num = cv(m.group(1)) if m else None
    q = sp(s[m.end():] if m else s)
    b = best_in_any(q, 0.50) if len(q) >= 5 else None
    own = f"自帶第{num}回" if num else ""
    if b:
        ph = preceding_hui(b[1])
        belong = f"第{ph[0]}回(行{ph[1]})" if ph else "无前置回号"
        print(f"  目录{i:>3} {own:<10} «{q[:15]:<15}» -> 行{b[1]:>6} 属 {belong}  sim={b[0]}")
        rows.append(dict(line=i, num=num, q=q, hit=list(b), belong=ph[0] if ph else None))
    else:
        print(f"  目录{i:>3} {own:<10} «{q[:15]:<15}» -> 无匹配")
        rows.append(dict(line=i, num=num, q=q, hit=None, belong=None))

json.dump(rows, io.open(r"D:\Program Files\WorkBuddy\bshtmp\work\bsf_belong.json",
                        "w", encoding="utf-8"), ensure_ascii=False, indent=1)
