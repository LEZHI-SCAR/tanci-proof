# -*- coding: utf-8 -*-
"""第 1/15/18 回的最终定位。

思路：
  这三回的首联在机械校对版正文里被 OCR 严重打散，长串匹配失效。
  改用**片段锚定**：把首联切成 2-3 字的小片段，在合法区间内统计各片段
  的共现位置（同一行或相邻行出现最多片段的位置 = 该回首联所在）。
  再用「该位置之后应紧跟正文叙述」的几何约束筛选。
"""
import re, io, json, sys
from collections import defaultdict
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from zhconv import to_traditional

FULL = r"D:\文稿夹\新书\繡像筆生花-全文整理.txt"
FINAL = r"D:\文稿夹\新书\繡像筆生花-機械校對版.txt"
HL = re.compile(r"^\s*第\s*([0-9一二三四五六七八九十百千零〇两兩]{1,8})\s*[回回]")
PUNCT = re.compile(r"[，。、；：？！「」『』《》〈〉…—·\s,.;:?!\"'()（）\[\]【】　]")

def sp(s): return PUNCT.sub("", s)

def lcs(a, b):
    if not a or not b: return 0
    prev = [0]*(len(b)+1)
    for ca in a:
        cur = [0]*(len(b)+1)
        for j, cb in enumerate(b, 1):
            cur[j] = prev[j-1]+1 if ca == cb else max(prev[j], cur[j-1])
        prev = cur
    return prev[-1]

D = {'零':0,'〇':0,'一':1,'二':2,'三':3,'四':4,'五':5,'六':6,'七':7,'八':8,'九':9}
def cv(s):
    if s.isdigit(): return int(s)
    if s == '十': return 10
    if s.count('十') == 1:
        a,b = s.split('十'); return (D.get(a,1) if a else 1)*10 + D.get(b,0)
    return D.get(s, 0)

full = io.open(FULL, encoding="utf-8").read().split("\n")
fin = io.open(FINAL, encoding="utf-8").read().split("\n")
body = next(i for i, ln in enumerate(fin) if HL.match(ln.strip()))

def full_head(n):
    for i, ln in enumerate(full):
        if i < 100: continue
        m = HL.match(ln.strip())
        if not m: continue
        if cv(m.group(1)) != n: continue
        h = to_traditional(sp(ln.strip()[m.end():]))
        if len(h) >= 4:
            return h
        for j in range(i+1, min(i+4, len(full))):
            if full[j].strip():
                return to_traditional(sp(full[j].strip()))
        return h
    return ""

# 全书短行（含正文 + 目录区）
allshort = []
for i, ln in enumerate(fin):
    c = sp(ln)
    if 0 < len(c) <= 12:
        allshort.append((i, c))

def frag_anchor(h, lo, hi, k=2):
    """片段共现统计：h 切成 k 字片段，找共现最多的行"""
    frags = [h[i:i+k] for i in range(0, len(h)-k+1)]
    frags = [f for f in frags if f.strip()]
    if not frags: return []
    # 片段 -> 出现行
    pos = defaultdict(list)
    for i, c in allshort:
        if not (lo <= i <= hi): continue
        for f in frags:
            if f in c:
                pos[f].append(i)
    # 找共同行
    votes = defaultdict(int)
    for f, ls in pos.items():
        for i in ls:
            votes[i] += 1
    return sorted(votes.items(), key=lambda kv: -kv[1])[:12]

def best_window(h, lo, hi, wlen=None):
    """在区间内找与 h 的 LCS 最大的**多行窗口**"""
    L = len(h)
    wins = []
    if wlen is None:
        wlen = [L, L+2, L+4, L+6, L+8]
    # 只考虑短行连续窗口
    idx = [i for i, c in allshort if lo <= i <= hi]
    for a in range(len(idx)):
        for b in range(a, min(a+6, len(idx))):
            txt = "".join(allshort[b][1])
            if len(txt) < L//2: continue
            if len(txt) > L*2: continue
            sc = lcs(h, txt) / L
            wins.append((sc, allshort[a][0], allshort[b][0], txt))
    wins.sort(reverse=True)
    return wins[:8]

for n, lo, hi in [(15, 26573, 31009), (18, 33562, 38251), (1, 0, 1521)]:
    h = full_head(n)
    print("=" * 66)
    print(f"### 第{n}回 区间({lo},{hi})  首联[{h[:30]}]")
    va = frag_anchor(h, lo, hi)
    print("  片段共现 TOP:", [(v, l) for v, l in va[:8]])
    wins = best_window(h, lo, hi)
    for sc, a, b, t in wins[:6]:
        print(f"  窗口 {sc:.2f} 行{a}-{b}: {t[:40]}")
