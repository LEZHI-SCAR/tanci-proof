# -*- coding: utf-8 -*-
"""建立 FINAL 目录行 -> 回次 的可靠映射。

两版目录内容相同（同一卷首目次），但 OCR 模型不同（简/繁）且版式切分不同。
做法：把两版目录都切成「行片段」序列，做序列对齐（带间隙的 NW），
      利用 FULL 目录中「行内自带回号」这一强锚点，把回次传播到 FINAL 目录行。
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

# ---- FULL 目录区：35-97，按回号切成 entry ----
entries = []      # (回次 or None, [片段])
cur_num = None
cur_frags = []
for i in range(34, 98):
    s = full[i].strip()
    if not s:
        continue
    if s.startswith('〔目录〕') or s.startswith('卷'):
        if cur_frags:
            entries.append((cur_num, cur_frags)); cur_num=None; cur_frags=[]
        continue
    m = HL.match(s)
    if m:
        if cur_frags:
            entries.append((cur_num, cur_frags))
        cur_num = cv(m.group(1))
        cur_frags = [sp(s[m.end():])]
    else:
        cur_frags.append(sp(s))
if cur_frags:
    entries.append((cur_num, cur_frags))

print("FULL 目录条目数:", len(entries))
for n, fr in entries:
    print(f"  第{n}回: {fr}")

# ---- FINAL 目录行 21-71 ----
frows = []
for i in range(21, 72):
    s = fin[i].strip()
    if not s: continue
    m = HL.match(s)
    frows.append(dict(line=i, num=(cv(m.group(1)) if m else None),
                       txt=sp(s[m.end():] if m else s)))
print("\nFINAL 目录行数:", len(frows))

# ---- 对齐：对每个 FULL entry 的片段块，找 FINAL 目录行的最佳匹配序列 ----
print("\n=== 条目级对齐 ===")
assign = {}          # FINAL 目录行号 -> 回次
for n, frags in entries:
    if n is None:
        continue
    # entry 的文本 = 片段拼接
    whole = "".join(frags)
    # 贪心：把 whole 依次在 FINAL 目录行序列中滑窗匹配
    used = set()
    idx = 0
    for fr in frags:
        if len(fr) < 4:
            continue
        best = None
        for r in frows:
            if r['line'] in used: continue
            sc = dice(fr, r['txt'])
            if best is None or sc > best[0]:
                best = (sc, r)
        if best and best[0] >= 0.40:
            assign[best[1]['line']] = n
            used.add(best[1]['line'])
            print(f"  第{n}回 片段«{fr[:14]}» -> 目录行{best[1]['line']} sim={best[0]:.2f}")
        else:
            print(f"  第{n}回 片段«{fr[:14]}» -> 无匹配")

print("\n=== 最终映射 ===")
for r in frows:
    print(f"  目录行{r['line']:>3} «{r['txt'][:18]:<18}» -> 第{assign.get(r['line'],'?')}回"
          + (f"  (自带回号第{r['num']}回)" if r['num'] else ""))

json.dump({"assign": assign, "frows": frows},
          io.open(r"D:\Program Files\WorkBuddy\bshtmp\work\bsf_assign.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1, default=str)
