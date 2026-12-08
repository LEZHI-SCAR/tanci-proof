# -*- coding: utf-8 -*-
"""对 4 个仍未定位的回次（15/18/24/28）做二次定位。

策略：
  1. 用《全文整理》该回的首联 **逐段降级**：取前 6 字 / 前 4 字 / 关键 3-gram
  2. 在《機械校對版》正文的**合法区间**内搜索（由前后已知回次界定）
  3. 区间来自已知定位结果的单调性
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

# 已定位（来自 bsf_locate2）
LOC = json.load(io.open(r"D:\Program Files\WorkBuddy\bshtmp\work\bsf_trad_locate.json",
                        encoding="utf-8"))
located = {int(k): v[1] for k, v in LOC.items() if v}
print("已定位:", sorted(located))

# 全文整理该回首联（繁体）
def full_head(n):
    for i, ln in enumerate(full):
        if i < 100: continue
        m = HL.match(ln.strip())
        if not m: continue
        if cv(m.group(1)) != n: continue
        h = to_traditional(sp(ln.strip()[m.end():]))
        if len(h) >= 4:
            return h
        # 首联为空则取下一行
        for j in range(i+1, min(i+4, len(full))):
            if full[j].strip():
                return to_traditional(sp(full[j].strip()))
        return h
    return ""

body = next(i for i, ln in enumerate(fin) if HL.match(ln.strip()))
clines = [sp(fin[i]) for i in range(body, len(fin))]
joined = "".join(clines)
lineof = []
for i, c in enumerate(clines):
    lineof.extend([body+i]*len(c))

def search(q, lo, hi):
    """在行区间 [lo,hi] 内搜索 q，返回 (score, 行号, 窗口)"""
    if not q: return None
    L = len(q)
    # 种子
    hits = set()
    for k in range(0, max(1, L-2)):
        g = q[k:k+3]
        if len(g) == 3:
            st = 0
            while True:
                p = joined.find(g, st)
                if p < 0: break
                if lo <= lineof[p] <= hi:
                    hits.add(p)
                st = p + 1
                if len(hits) > 3000: break
    cand = set()
    for p in hits:
        for d in range(-L, L+1):
            if 0 <= p+d < len(joined):
                cand.add(p+d)
    best = None
    for st in cand:
        win = joined[st:st+L]
        if len(win) < 3: continue
        if not (lo <= lineof[st] <= hi): continue
        s = lcs(q, win)
        if best is None or s > best[0]:
            best = (s, st, win)
    if best is None: return None
    return (best[0]/L, lineof[best[1]], best[2])

# 缺 15/18/24/28 的合法区间
order = sorted(located.items())
for n in (15, 18, 24, 28):
    prev = max([p for k, p in order if k < n], default=body)
    nxt = min([p for k, p in order if k > n], default=len(fin))
    h = full_head(n)
    print(f"\n### 第{n}回 区间({prev},{nxt})  首联[{h[:24]}]")
    best = None
    for cut in (len(h), 10, 8, 6, 5, 4):
        q = h[:cut]
        r = search(q, prev, nxt)
        if r and (best is None or r[0] > best[0]):
            best = r
            if r[0] > 0.8: break
    if best:
        print(f"  -> {best[0]:.2f} @行{best[1]} «{best[2][:24]}»")
        located[n] = best[1]
    else:
        print("  -> 仍无匹配")

print("\n=== 全部定位结果（按回次）===")
for n in range(1, 33):
    print(f"  第{n:>2}回 -> 行 {located.get(n, '??')}")
json.dump(located, io.open(r"D:\Program Files\WorkBuddy\bshtmp\work\bsf_all_locate.json",
                           "w", encoding="utf-8"), ensure_ascii=False, indent=1)
