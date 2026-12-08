# -*- coding: utf-8 -*-
"""统计修正后的标记行正则能命中多少行（含 OCR 变体），并列出未命中的候选。

候选判据：形如「第 + 数字串 + 卷/册类字」，且整行只由这些字符构成。
"""
import os
import re
import sys
import json
import collections

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_dp import load_rows

BASE = r"D:\Program Files\WorkBuddy\bshtmp"

DIG = "0-9０-９零〇○一二三四五六七八九十百千万萬廿卅兩两壹贰叁肆伍陆柒捌玖拾佰仟"
SUF = "卷巻冊册回集章"

RE = re.compile(r"^第[%s]+[%s]$" % (DIG, SUF))
# 更宽：允许末尾字是 OCR 近形字
RE2 = re.compile(r"^第[%s]+[%s巷州卷%s]$" % (DIG, SUF, SUF))

d = json.load(open(os.path.join(BASE, "work", "lhm_teng_base3.json"), encoding="utf-8"))
pages = d["pages"]
rows = load_rows(pages)

hit = []
near = []
for i, (h, pi, li) in enumerate(rows):
    t = h.strip()
    if not t.startswith("第"):
        continue
    if len(t) > 10:
        continue
    if RE.match(t):
        hit.append((i, pages[pi]["f"], t))
    elif RE2.match(t):
        near.append((i, pages[pi]["f"], t))

print("正文行 %d" % len(rows))
print("严格命中（RE）: %d 行" % len(hit))
c = collections.Counter(t for _, _, t in hit)
for t, n in c.most_common(30):
    print("   %-12s x%d" % (t, n))
print("宽松命中（RE2 多出的 OCR 变体）: %d 行" % len(near))
c2 = collections.Counter(t for _, _, t in near)
for t, n in c2.most_common(30):
    print("   %-12s x%d" % (t, n))

# 每个文件里「首个命中行的行号占比」——标记行应当出现在册首
pos = collections.defaultdict(list)
for i, f, t in hit:
    pos[f].append(i)
cnt_first = sum(1 for f, v in pos.items() if v and v[0] == min(v))
print("文件数（命中集合内）%d，其中首个标记行即文件首行索引的 %d"
      % (len(pos), cnt_first))

# 看看命中行的位置分布：是否集中在每个文件的开头
first_ratio = []
for f, v in pos.items():
    # 该文件所有行中最小行号
    all_rows = [i for i, (h, pi, li) in enumerate(rows) if pages[pi]["f"] == f]
    if all_rows:
        first_ratio.append((v[0] - all_rows[0], f, len(all_rows), len(v)))
first_ratio.sort()
print("标记行相对册首偏移（最小 15 个）:")
for off, f, n, k in first_ratio[:15]:
    print("   off=%-4d %-46s 册内行数=%-5d 标记数=%d" % (off, f, n, k))
