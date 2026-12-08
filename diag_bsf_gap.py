# -*- coding: utf-8 -*-
"""打印机械校对版中 6 个缺失回次的区间边界与候选插入点。"""
import re, io

FINAL = r"D:\文稿夹\新书\繡像筆生花-機械校對版.txt"
HUI_LINE = re.compile(r"^\s*第\s*([0-9一二三四五六七八九十百千零〇两兩]{1,8})\s*[回回]")

lines = io.open(FINAL, encoding="utf-8").read().split("\n")
ex = {}
for i, ln in enumerate(lines):
    m = HUI_LINE.match(ln.strip())
    if m:
        ex.setdefault(m.group(1), []).append(i)
have = sorted(ex, key=lambda k: ex[k][0])
print("现有回号行:", {k: ex[k][0] for k in have})

def cn(s):
    d = {'零':0,'〇':0,'一':1,'二':2,'三':3,'四':4,'五':5,'六':6,'七':7,'八':8,'九':9}
    if s.isdigit(): return int(s)
    if s == '十': return 10
    if s.count('十') == 1:
        a,b = s.split('十')
        return (d.get(a,1) if a else 1)*10 + d.get(b,0)
    return d.get(s,0)

order = sorted(((cn(k), ex[k][0]) for k in ex if cn(k) >= 1))
pos = dict(order)
miss = [n for n in range(1,33) if n not in pos]
print("缺:", miss)

for n in miss:
    prev = max([p for k,p in order if k < n])
    nxt  = min([p for k,p in order if k > n])
    print("="*72)
    print(f"### 第{n}回  区间 ({prev}, {nxt})  跨度 {nxt-prev}")
    # 前 12 行
    print("  --- 区间起始 ---")
    for j in range(prev, min(prev+10, len(lines))):
        print(f"   {j}: {lines[j][:72]}")
    # 中间搜索含"第X回"痕迹
    for j in range(prev, nxt):
        if re.search(r'第[0-9一二三四五六七八九十百零兩两]{1,5}[回回]', lines[j]):
            print(f"   *{j}: {lines[j][:72]}")
    print("  --- 区间结束 ---")
    for j in range(max(prev, nxt-10), min(nxt+4, len(lines))):
        print(f"   {j}: {lines[j][:72]}")
