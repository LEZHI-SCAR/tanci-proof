# -*- coding: utf-8 -*-
"""用机械校对版【自己的目录区】联句定位正文回目位置。

发现：机械校对版第 21-71 行是卷首目次，每行一句（繁体 OCR，与正文同模型）。
     正文里必然重复出现同样的联句 —— 用它做锚点比用简体《全文整理》准得多。
"""
import re, io, json
from collections import defaultdict

FINAL = r"D:\文稿夹\新书\繡像筆生花-機械校對版.txt"
HL = re.compile(r"^\s*第\s*([0-9一二三四五六七八九十百千零〇两兩]{1,8})\s*[回回]")
PUNCT = re.compile(r"[，。、；：？！「」『』《》〈〉…—·\s,.;:?!\"'()（）\[\]【】　]")

def sp(s):
    return PUNCT.sub("", s)

def dice(a, b):
    A, B = set(a), set(b)
    if not A or not B:
        return 0.0
    return 2.0 * len(A & B) / (len(A) + len(B))

lines = io.open(FINAL, encoding="utf-8").read().split("\n")

# 目录区：15..71（目次的联句行）
toc_start = 15
toc_end = 71
toc = []
for i in range(toc_start, toc_end + 1):
    s = lines[i].strip()
    if not s:
        continue
    m = HL.match(s)
    if m:
        toc.append((i, "HUI", m.group(1), s[m.end():]))
    else:
        toc.append((i, "TXT", None, s))

print("目录区条目:", len(toc))
for i, kind, num, txt in toc:
    print(f"  {i} [{kind}] {num or ''} {txt[:24]}")

# 正文起点
body = next(i for i, ln in enumerate(lines) if HL.match(ln.strip()))

# 正文清洗
body_clean = [sp(lines[i]) for i in range(body, len(lines))]
inv = defaultdict(list)
for k, c in enumerate(body_clean):
    for ch in set(c):
        inv[ch].append(k)

print("\n--- 在正文中定位每个目录联句 ---")
res = []
for i, kind, num, txt in toc:
    q = sp(txt)
    if len(q) < 5:
        continue
    need = set(q)
    cand = defaultdict(int)
    for c in need:
        for k in inv.get(c, ()):
            cand[k] += 1
    thr = max(2, int(len(need) * 0.55))
    best = None
    for k, cnt in cand.items():
        if cnt < thr:
            continue
        hl = body_clean[k]
        for w in (len(q), len(q) - 2, len(q) + 2):
            if w < 4 or w > len(hl):
                continue
            for s in range(0, len(hl) - w + 1):
                sc = dice(q, hl[s:s+w])
                if sc >= 0.60 and (best is None or sc > best[0]):
                    best = (sc, k + body, hl[s:s+w])
    tag = f"第{num}回" if kind == "HUI" else ""
    if best:
        print(f"  目录{i} {tag} [{txt[:16]}] -> {best[0]:.2f} @行{best[1]} «{best[2][:18]}»")
        res.append(dict(toc=i, kind=kind, num=num, txt=txt,
                        sc=round(best[0], 3), line=best[1], win=best[2]))
    else:
        print(f"  目录{i} {tag} [{txt[:16]}] -> 无匹配")

json.dump(res, io.open(r"D:\Program Files\WorkBuddy\bshtmp\work\bsf_tocmatch.json",
                       "w", encoding="utf-8"), ensure_ascii=False, indent=1)
