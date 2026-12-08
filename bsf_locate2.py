# -*- coding: utf-8 -*-
"""《筆生花》回目定位 —— 简繁归一 + LCS（最终方案）

核心改进
--------
1. 用 Windows LCMapStringEx 把《全文整理》（简体）转成繁体，
   与《機械校對版》（繁体）处在同一字符空间 —— 这是之前所有匹配失败的根本原因。
2. 锚点统一用**《全文整理》正文的「第N回　首联」行**（32 个，回号与首联同行，权威）。
3. 在《機械校對版》正文里用 LCS（顺序敏感）滑窗定位每回首联。
4. 输出：每回的「回号行位置」应插入在首联之前；已有回号行则核验一致性。
"""
import re, io, json, sys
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

# ---- A. 全文整理正文：32 回的「第N回　首联」行，转繁体 ----
A = {}
for i, ln in enumerate(full):
    if i < 100: continue
    m = HL.match(ln.strip())
    if not m: continue
    n = cv(m.group(1))
    if not (1 <= n <= 32) or n in A: continue
    head = to_traditional(sp(ln.strip()[m.end():]))
    nxt = ""
    for j in range(i+1, min(i+4, len(full))):
        if full[j].strip():
            nxt = to_traditional(sp(full[j].strip())); break
    A[n] = dict(idx=i, head=head, nxt=nxt)

print("锚点:", len(A))
for n in sorted(A):
    print(f"  第{n:>2}回 head=[{A[n]['head'][:20]}] next=[{A[n]['nxt'][:20]}]")

# ---- B. 机械校对版正文：拼接 + 行索引 ----
body = next(i for i, ln in enumerate(fin) if HL.match(ln.strip()))
clines = [sp(fin[i]) for i in range(body, len(fin))]
joined = "".join(clines)
lineof = []
for i, c in enumerate(clines):
    lineof.extend([body+i]*len(c))
print("\n正文拼接长度:", len(joined))

def locate(q, thr=0.45):
    """在拼接文本里定位 q 的最佳 LCS 匹配。
    加速：先用 q 的若干 4-gram 做种子检索，只在种子附近做 LCS。
    返回 (score, 行号, 窗口)
    """
    if not q: return None
    L = len(q)
    # 种子：取 q 中若干个 4-gram
    seeds = []
    for k in range(0, max(1, L-3)):
        g = q[k:k+4]
        if len(g) == 4:
            seeds.append(g)
    hits = set()
    for g in seeds:
        st = 0
        while True:
            p = joined.find(g, st)
            if p < 0: break
            hits.add(p)
            st = p + 1
            if len(hits) > 4000: break
    cand = set()
    for p in hits:
        for d in range(-L, L+1):
            if 0 <= p+d <= len(joined)-1:
                cand.add(p+d)
    if not cand:
        # 退化为全扫（罕见）
        cand = range(0, max(1, len(joined)-L+1), 7)
    best = None
    for st in cand:
        win = joined[st:st+L]
        if len(win) < 3: continue
        s = lcs(q, win)
        if best is None or s > best[0]:
            best = (s, st, win)
    if best is None or best[0] < thr*L:
        return None
    return (best[0]/L, lineof[best[1]], best[2])

print("\n=== 定位每回首联（繁体归一后 LCS）===")
res = {}
for n in sorted(A):
    a = A[n]
    src = a['head'] if len(a['head']) >= 6 else a['nxt']
    r = locate(src)
    res[n] = r
    print(f"第{n:>2}回 [{src[:20]}] -> " +
          (f"{r[0]:.2f} @行{r[1]} «{r[2][:20]}»" if r else "无"))

json.dump({str(k): (list(v) if v else None) for k, v in res.items()},
          io.open(r"D:\Program Files\WorkBuddy\bshtmp\work\bsf_trad_locate.json",
                  "w", encoding="utf-8"), ensure_ascii=False, indent=1)
