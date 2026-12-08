# -*- coding: utf-8 -*-
"""核验：机械校对版每个回号行之后的首联，是否真的是该回的首联。

数据源：
  A. 《全文整理》正文第 N 回行 = 「第N回　首联」        （权威配对）
  B. 《机械校对版》正文 第 N 回行 = 单独一行「第N回」
比较 B 的回号行之后 1~4 行的内容 vs A 的首联，判断是否对齐。
"""
import re, io, json

FULL = r"D:\文稿夹\新书\繡像筆生花-全文整理.txt"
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

full = io.open(FULL, encoding="utf-8").read().split("\n")
fin = io.open(FINAL, encoding="utf-8").read().split("\n")

# A: 全文整理正文回号行 -> 首联
A = {}
for i, ln in enumerate(full):
    if i < 100: continue
    m = HL.match(ln.strip())
    if not m: continue
    n = cv(m.group(1))
    if not (1 <= n <= 32) or n in A: continue
    head = sp(ln.strip()[m.end():])
    nxt = ""
    for j in range(i+1, min(i+4, len(full))):
        if full[j].strip():
            nxt = sp(full[j].strip()); break
    A[n] = dict(idx=i, head=head, nxt=nxt)

# B: 机械校对版回号行
B = {}
for i, ln in enumerate(fin):
    m = HL.match(ln.strip())
    if not m: continue
    n = cv(m.group(1))
    if 1 <= n <= 32 and n not in B:
        B[n] = i

print(f"{'回':>4} {'FIN行':>7} {'全文首联':<18} {'FIN后1-4行':<34} {'sim':>5}  判定")
for n in sorted(B):
    i = B[n]
    tail = "".join(sp(fin[j]) for j in range(i+1, min(i+5, len(fin))))
    head = A.get(n, {}).get('head', '')
    src = head if len(head) >= 6 else A.get(n, {}).get('nxt', '')
    sc = dice(src, tail[:len(src)+2]) if src else 0
    ok = "OK" if sc >= 0.5 else ("**错位**" if sc >= 0.25 else "**不符**")
    print(f"{n:>4} {i:>7} {src[:18]:<18} {tail[:34]:<34} {sc:>5.2f}  {ok}")
