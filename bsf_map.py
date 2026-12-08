# -*- coding: utf-8 -*-
"""建立 目录联句行 -> 回次 的映射（用《全文整理》目录区的回号做桥梁）。

《全文整理》目录区（第 35-97 行）含 32 回的「第N回 + 联句」，
《机械校对版》目录区（第 21-71 行）是同内容的繁体 OCR 联句行（顺序被 OCR 打乱）。
两版通过「联句文本」互相匹配，就能把机械校对版的目录行映射到回次。
"""
import re, io, json

FULL = r"D:\文稿夹\新书\繡像筆生花-全文整理.txt"
FINAL = r"D:\文稿夹\新书\繡像筆生花-機械校對版.txt"
HL = re.compile(r"^\s*第\s*([0-9一二三四五六七八九十百千零〇两兩]{1,8})\s*[回回]")
PUNCT = re.compile(r"[，。、；：？！「」『』《》〈〉…—·\s,.;:?!\"'()（）\[\]【】　,·]")

def sp(s):
    return PUNCT.sub("", s)

def dice(a, b):
    A, B = set(a), set(b)
    if not A or not B:
        return 0.0
    return 2.0 * len(A & B) / (len(A) + len(B))

D = {'零':0,'〇':0,'一':1,'二':2,'三':3,'四':4,'五':5,'六':6,'七':7,'八':8,'九':9}
def cv(s):
    if s.isdigit(): return int(s)
    if s == '十': return 10
    if s.count('十') == 1:
        a, b = s.split('十'); return (D.get(a,1) if a else 1)*10 + D.get(b,0)
    return D.get(s, 0)

full = io.open(FULL, encoding="utf-8").read().split("\n")
fin = io.open(FINAL, encoding="utf-8").read().split("\n")

# ---- 全文整理目录区：每回 = 一行「第N回 + 联句」 ----
ftoc = {}
for i in range(30, 100):
    m = HL.match(full[i].strip())
    if not m: continue
    n = cv(m.group(1))
    if not (1 <= n <= 32): continue
    if n in ftoc: continue
    ftoc[n] = dict(line=i, head=sp(full[i].strip()[m.end():]),
                   full=full[i].strip())
print("全文整理目录回次:", sorted(ftoc))

# ---- 机械校对版目录区：51 个联句行（21-71） ----
flines = []
for i in range(21, 72):
    s = fin[i].strip()
    if not s: continue
    m = HL.match(s)
    if m:
        flines.append(dict(line=i, num=cv(m.group(1)), txt=sp(s[m.end():]), raw=s))
    else:
        flines.append(dict(line=i, num=None, txt=sp(s), raw=s))
print("机械校对版目录行:", len(flines))

# ---- 匹配：每个机械目录行 → 最相似的全文目录联句 ----
print("\n--- 目录行 → 回次 匹配 ---")
assign = {}
for f in flines:
    best = None
    for n, t in ftoc.items():
        sc = dice(f['txt'], t['head'])
        if best is None or sc > best[0]:
            best = (sc, n)
    if best and best[0] >= 0.45:
        assign[f['line']] = best[1]
        print(f"  行{f['line']:>3} «{f['txt'][:16]:<16}» -> 第{best[1]}回 (sim {best[0]:.2f})")
    else:
        print(f"  行{f['line']:>3} «{f['txt'][:16]:<16}» -> ? (sim {best[0]:.2f} / {f['num']})")

json.dump({"ftoc": ftoc, "assign": assign,
           "flines": flines},
          io.open(r"D:\Program Files\WorkBuddy\bshtmp\work\bsf_map.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1, default=str)
