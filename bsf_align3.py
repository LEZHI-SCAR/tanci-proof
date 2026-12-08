# -*- coding: utf-8 -*-
"""《筆生花》回目定位 —— 三段式对齐（最终版）

思路
----
1. 《全文整理》卷首目录：按「第N回 + 若干联句行」解析成 (回次 -> [联句行])，
   并保留每个联句行的**绝对顺序号**。
2. 机械校对版卷首目录：同样切成行序列。两版目录内容相同、顺序号对应，
   用 **NW 序列对齐**把机械校对版目录行映射到 (回次, 联句序号)。
3. 机械校对版正文：回目联句必然独立成短行。用 **LCS（顺序敏感）**
   在正文短行里定位每个目录联句行。
4. 对每个回：
   - 若正文已有「第N回」行且其后紧跟该回首联 -> 正确，不动。
   - 若正文缺「第N回」行 -> 在首联出现位置**前一行**插入「第N回」（只增不删）。
   - 若正文有回号行但其后不是该回首联 -> 报告为「标签错位」，人工核查。
"""
import re, io, json, sys
from collections import defaultdict

FULL = r"D:\文稿夹\新书\繡像筆生花-全文整理.txt"
FINAL = r"D:\文稿夹\新书\繡像筆生花-機械校對版.txt"
HL = re.compile(r"^\s*第\s*([0-9一二三四五六七八九十百千零〇两兩]{1,8})\s*[回回]")
PUNCT = re.compile(r"[，。、；：？！「」『』《》〈〉…—·\s,.;:?!\"'()（）\[\]【】　]")

def sp(s): return PUNCT.sub("", s)

def lcs(a, b):
    """a、b 字符串的最长公共子序列长度（滚动数组）"""
    if not a or not b: return 0
    prev = [0]*(len(b)+1)
    for ca in a:
        cur = [0]*(len(b)+1)
        for j, cb in enumerate(b, 1):
            cur[j] = prev[j-1]+1 if ca == cb else max(prev[j], cur[j-1])
        prev = cur
    return prev[-1]

def score(a, b):
    """位置敏感的相似度：LCS / max(len)"""
    if not a or not b: return 0.0
    return lcs(a, b) / max(len(a), len(b))

D = {'零':0,'〇':0,'一':1,'二':2,'三':3,'四':4,'五':5,'六':6,'七':7,'八':8,'九':9}
def cv(s):
    if s.isdigit(): return int(s)
    if s == '十': return 10
    if s.count('十') == 1:
        a,b = s.split('十'); return (D.get(a,1) if a else 1)*10 + D.get(b,0)
    return D.get(s, 0)

full = io.open(FULL, encoding="utf-8").read().split("\n")
fin = io.open(FINAL, encoding="utf-8").read().split("\n")

# ============ 1. FULL 目录解析 ============
ftoc_rows = []      # [(abs_seq, 回次 or None, 文本)]
for i in range(34, 98):
    s = full[i].strip()
    if not s: continue
    if s.startswith('〔目录〕') or re.match(r'^卷[一二三四五六七八九十]', s):
        continue
    m = HL.match(s)
    if m:
        ftoc_rows.append((len(ftoc_rows), cv(m.group(1)), sp(s[m.end():])))
    else:
        ftoc_rows.append((len(ftoc_rows), None, sp(s)))
print("FULL 目录行数:", len(ftoc_rows))

# 回次归属：每个「第N回」行开启一回，其后无回号的行归属该回
ftoc_entries = []   # [(回次, [行序号...])]
cur = None
for seq, num, t in ftoc_rows:
    if num is not None:
        if cur is not None: ftoc_entries.append(cur)
        cur = (num, [])
    elif cur is not None:
        cur[1].append(seq)
if cur: ftoc_entries.append(cur)
print("FULL 目录回次条目:", len(ftoc_entries))

# ============ 2. FINAL 目录行 ============
frows = []
for i in range(21, 72):
    s = fin[i].strip()
    if not s: continue
    m = HL.match(s)
    frows.append(dict(i=len(frows), line=i, num=(cv(m.group(1)) if m else None),
                       txt=sp(s[m.end():] if m else s)))
print("FINAL 目录行数:", len(frows))

# ============ 3. NW 对齐 FULL 目录行 -> FINAL 目录行 ============
def nw_align(A, B, gap=-0.30):
    n, m = len(A), len(B)
    S = [[0.0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): S[i][0] = gap*i
    for j in range(m+1): S[0][j] = gap*j
    for i in range(1, n+1):
        for j in range(1, m+1):
            s = score(A[i-1], B[j-1])
            S[i][j] = max(S[i-1][j-1] + (s if s >= 0.35 else gap),
                          S[i-1][j] + gap,
                          S[i][j-1] + gap)
    # 回溯
    i, j = n, m
    pairs = []
    while i > 0 and j > 0:
        s = score(A[i-1], B[j-1])
        diag = S[i-1][j-1] + (s if s >= 0.35 else gap)
        if abs(S[i][j] - diag) < 1e-9:
            pairs.append((i-1, j-1, s)); i -= 1; j -= 1
        elif abs(S[i][j] - (S[i-1][j] + gap)) < 1e-9:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs

A_txt = [t for _, _, t in ftoc_rows]
B_txt = [r['txt'] for r in frows]
pairs = nw_align(A_txt, B_txt)
print(f"对齐配对数: {len(pairs)}")

# 建立 FINAL 目录行 -> (回次, 该回内联句序号)
f2meta = {}
entry_of = {}
for e_i, (num, seqs) in enumerate(ftoc_entries):
    for k, s in enumerate(seqs):
        entry_of[s] = (num, k+1)
for ai, bi, s in pairs:
    if ai in entry_of:
        num, k = entry_of[ai]
        f2meta[bi] = (num, k, round(s, 3))
print("\n=== FINAL 目录行 -> (回次, 联句序) ===")
for r in frows:
    m = f2meta.get(r['i'])
    print(f"  目录行{r['line']:>3} «{r['txt'][:18]:<18}» -> " +
          (f"第{m[0]}回 联{m[1]} (sim {m[2]})" if m else "?"))

json.dump({"f2meta": {str(k): v for k, v in f2meta.items()},
           "frows": frows},
          io.open(r"D:\Program Files\WorkBuddy\bshtmp\work\bsf_meta.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1, default=str)
