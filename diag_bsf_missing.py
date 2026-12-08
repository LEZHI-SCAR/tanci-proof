# -*- coding: utf-8 -*-
"""对比打印缺失回次在《全文整理》与《机械校对版》中的实际上下文。"""
import re, io, json

FULL = r"D:\文稿夹\新书\繡像筆生花-全文整理.txt"
FINAL = r"D:\文稿夹\新书\繡像筆生花-機械校對版.txt"
HUI_LINE = re.compile(r"^\s*第\s*([0-9一二三四五六七八九十百千零〇两兩]{1,8})\s*[回回]")

full = io.open(FULL, encoding="utf-8").read().split("\n")
fin = io.open(FINAL, encoding="utf-8").read().split("\n")

anchors = json.load(io.open(r"D:\Program Files\WorkBuddy\bshtmp\work\bsf_anchor.json", encoding="utf-8"))

# 现有回号行
ex = {}
for i, ln in enumerate(fin):
    m = HUI_LINE.match(ln.strip())
    if m:
        ex.setdefault(m.group(1), []).append(i)

for tgt in (14, 21, 23, 26, 28, 31):
    a = [x for x in anchors if x["n"] == tgt][0]
    print("=" * 70)
    print(f"### 第{tgt}回  全文整理锚点行 {a['idx']}  head=[{a['head']}] next=[{a['nxt']}]")
    for j in range(a["idx"] - 2, a["idx"] + 6):
        if 0 <= j < len(full):
            print(f"  FULL {j}: {full[j][:70]}")
    # 机械校对版：在前后回号之间找
    print("  --- FIN 区间 ---")
    # 找前后最近的回号行
    prev = 0
    for k in sorted(ex):
        if ex[k][0] < 0:
            continue
    # 简单：取按行号排序的所有回号行
    allh = sorted([(v[0], k) for k, v in ex.items()])
    pos = [p for p, k in allh]
    # 找 tgt 缺失，找最近的可用区段
    cand = [i for i, ln in enumerate(fin)
            if re.search(r"送行|吐幽情|參聖母|参圣母|乞恩封|語譜情|善周旋", ln)]
    print("  含关键字行:", cand[:20])
    for c in cand[:6]:
        for j in range(max(0, c - 3), min(len(fin), c + 5)):
            print(f"   FIN {j}: {fin[j][:70]}")
        print("   ...")
