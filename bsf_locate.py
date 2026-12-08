# -*- coding: utf-8 -*-
"""定位 6 个缺失回目的插入点。

锚点来源（优先级递减）：
  1. 机械校对版自身目录区的繁体联句（与正文同一 OCR 模型，文本一致性最高）
  2. 全文整理目录区的简体联句
  3. 全文整理正文的回号行首联
匹配范围只取**短行**（去标点后 ≤10 字）—— 回目联句在正文里必然独立成短行。
"""
import re, io, json
from collections import defaultdict

FINAL = r"D:\文稿夹\新书\繡像筆生花-機械校對版.txt"
FULL = r"D:\文稿夹\新书\繡像筆生花-全文整理.txt"
HL = re.compile(r"^\s*第\s*([0-9一二三四五六七八九十百千零〇两兩]{1,8})\s*[回回]")
PUNCT = re.compile(r"[，。、；：？！「」『』《》〈〉…—·\s,.;:?!\"'()（）\[\]【】　]")

def sp(s):
    return PUNCT.sub("", s)

def dice(a, b):
    A, B = set(a), set(b)
    if not A or not B: return 0.0
    return 2.0 * len(A & B) / (len(A) + len(B))

fin = io.open(FINAL, encoding="utf-8").read().split("\n")
full = io.open(FULL, encoding="utf-8").read().split("\n")
body = next(i for i, ln in enumerate(fin) if HL.match(ln.strip()))

# 正文短行索引
short = []
for i in range(body, len(fin)):
    c = sp(fin[i])
    if 0 < len(c) <= 10:
        short.append((i, c))
print("正文短行数:", len(short))

inv = defaultdict(list)
for k, (i, c) in enumerate(short):
    for ch in set(c):
        inv[ch].append(k)

def best_in_short(q, thr=0.50):
    if len(q) < 4: return None
    need = set(q)
    cand = defaultdict(int)
    for ch in need:
        for k in inv.get(ch, ()): cand[k] += 1
    t = max(2, int(len(need) * 0.55))
    best = None
    for k, cnt in cand.items():
        if cnt < t: continue
        i, c = short[k]
        for w in (len(q), len(q)-1, len(q)+1):
            if w < 4 or w > len(c): continue
            for s in range(0, len(c)-w+1):
                sc = dice(q, c[s:s+w])
                if sc >= thr and (best is None or sc > best[0]):
                    best = (round(sc,3), i, c[s:s+w])
    return best

# ---- 机械校对版目录区 21-71 ----
mtoc = []
for i in range(21, 72):
    s = fin[i].strip()
    if not s: continue
    m = HL.match(s)
    mtoc.append((i, cv_num(m.group(1)) if m else None, sp(s[m.end():] if m else s)))

D = {'零':0,'〇':0,'一':1,'二':2,'三':3,'四':4,'五':5,'六':6,'七':7,'八':8,'九':9}
def cv_num(s):
    if s.isdigit(): return int(s)
    if s == '十': return 10
    if s.count('十') == 1:
        a,b = s.split('十'); return (D.get(a,1) if a else 1)*10 + D.get(b,0)
    return D.get(s, 0)

print("\n=== 机械目录行 → 正文短行最佳匹配（阈值 0.45） ===")
mtoc_hits = []
for i, num, q in mtoc:
    if len(q) < 5: continue
    b = best_in_short(q, 0.45)
    mtoc_hits.append(dict(line=i, num=num, q=q, hit=b))
    tag = f"[含回号 第{num}回]" if num else ""
    print(f"  目录{i:>3} {tag:<14} «{q[:16]:<16}» -> " +
          (f"{b[0]:.2f} @行{b[1]} «{b[2]}»" if b else "无"))

json.dump(mtoc_hits, io.open(r"D:\Program Files\WorkBuddy\bshtmp\work\bsf_mtoc.json",
                             "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
