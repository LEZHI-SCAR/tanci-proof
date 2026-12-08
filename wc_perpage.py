# -*- coding: utf-8 -*-
import sys, re
sys.path.insert(0, r"D:/Program Files/WorkBuddy/bshtmp")
from djvu_text import extract_text, PAGE_RE

path = sys.argv[1]
txt = extract_text(path)
marks = [(int(m.group(1)), m.start()) for m in PAGE_RE.finditer(txt)]
counts = []
for idx, (num, start) in enumerate(marks):
    end = marks[idx+1][1] if idx+1 < len(marks) else len(txt)
    body = txt[start:end]
    words = re.findall(r'"[^"]*"', body)
    counts.append((num, len(words)))

print(f"# pages={len(counts)}")
# 打印全部页数+字数，找稀疏页
for num, c in counts:
    print(f"{num:3d}:{c}")
