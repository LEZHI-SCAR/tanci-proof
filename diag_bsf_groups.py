# -*- coding: utf-8 -*-
"""检测机械校对版正文中的「回目联句组」。

特征：目录区之后，正文里以全角缩进开头、去标点后 ≤12 字的短行。
回目联句 = 回号行后紧跟的 2~4 个这样的短行。
先用已知 26 个回号行验证检测器，再找「没有回号行的短行组」。
"""
import re, io, json

FINAL = r"D:\文稿夹\新书\繡像筆生花-機械校對版.txt"
HL = re.compile(r"^\s*第\s*([0-9一二三四五六七八九十百千零〇两兩]{1,8})\s*[回回]")
PUNCT = re.compile(r"[，。、；：？！「」『』《》〈〉…—·\s,.;:?!\"'()（）\[\]【】　]")

lines = io.open(FINAL, encoding="utf-8").read().split("\n")
body = next(i for i, ln in enumerate(lines) if HL.match(ln.strip()))
print("正文起点:", body)

def core(s):
    return PUNCT.sub("", s)

short = []
for i in range(body, len(lines)):
    s = lines[i]
    c = core(s)
    if 0 < len(c) <= 12:
        short.append(i)
print("短行数:", len(short))

# 分组：连续行号
groups = []
cur = [short[0]]
for a, b in zip(short, short[1:]):
    if b - a <= 2:
        cur.append(b)
    else:
        groups.append(cur); cur = [b]
groups.append(cur)
groups = [g for g in groups if len(g) >= 2]
print("连续短行组数:", len(groups))

# 已知回号行
hui = {}
for i in range(body, len(lines)):
    m = HL.match(lines[i].strip())
    if m:
        d = {'零':0,'〇':0,'一':1,'二':2,'三':3,'四':4,'五':5,'六':6,'七':7,'八':8,'九':9}
        s = m.group(1)
        if s.isdigit(): n = int(s)
        elif s == '十': n = 10
        elif s.count('十') == 1:
            a, b = s.split('十'); n = (d.get(a,1) if a else 1)*10 + d.get(b,0)
        else: n = d.get(s, 0)
        if 1 <= n <= 32:
            hui.setdefault(n, i)

print("已知回号:", {k: v for k, v in sorted(hui.items())})

# 每个短行组：是否紧跟一个回号行
print("\n--- 短行组与回号行的关系 ---")
tagged = set()
for g in groups:
    prev = g[0] - 1
    is_hui = prev in set(hui.values())
    if is_hui:
        n = [k for k, v in hui.items() if v == prev][0]
        tagged.add(g[0])
        print(f"组 {g[0]}-{g[-1]}  前一行=回号 第{n}回")
    else:
        print(f"组 {g[0]}-{g[-1]}  *** 无回号 ***  首行: {lines[g[0]][:40]}")

json.dump({"groups": groups, "hui": hui},
          io.open(r"D:\Program Files\WorkBuddy\bshtmp\work\bsf_groups.json", "w", encoding="utf-8"),
          ensure_ascii=False)
