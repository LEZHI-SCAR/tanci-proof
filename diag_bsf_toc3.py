# -*- coding: utf-8 -*-
"""诊断2：《全文整理》正文的回目行（回号+首联同行）"""
import re, io

FULL = r"D:\文稿夹\新书\繡像筆生花-全文整理.txt"
lines = io.open(FULL, encoding="utf-8").read().split("\n")
HUI = re.compile(r"^\s*第\s*([0-9一二三四五六七八九十百千零〇两兩]{1,8})\s*[回回]")
rows = []
for i, ln in enumerate(lines):
    if i < 100:
        continue
    m = HUI.match(ln.strip())
    if m:
        rows.append((i, m.group(1), ln.strip()))
print("正文中回号行数:", len(rows))
for i, g, ln in rows:
    print(i, g, "|", ln[:60])
