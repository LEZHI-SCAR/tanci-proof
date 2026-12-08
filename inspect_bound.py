# -*- coding: utf-8 -*-
import sys
sys.path.insert(0, r"D:/Program Files/WorkBuddy/bshtmp")
from djvu_text import extract_text, PAGE_RE

path = sys.argv[1]
kw = sys.argv[2] if len(sys.argv) > 2 else "回"
txt = extract_text(path)

# 按页切分
marks = [(int(m.group(1)), m.start()) for m in PAGE_RE.finditer(txt)]
print(f"总页数标记: {len(marks)}")
for idx, (num, start) in enumerate(marks):
    end = marks[idx+1][1] if idx+1 < len(marks) else len(txt)
    body = txt[start:end]
    if kw in body:
        # 打印该页去格式后的文字（去掉 set-txt/page/line/word 等结构）
        import re
        words = re.findall(r'"([^"]*)"', body)
        flat = " ".join(words)
        print(f"--- page {num} (含{kw}) 文字片段: {flat[:120]}")
