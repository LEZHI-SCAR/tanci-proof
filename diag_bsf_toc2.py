# -*- coding: utf-8 -*-
"""诊断：从《筆生花·全文整理》里抽卷首目次区的 32 回联句。"""
import re, io

FULL = r"D:\文稿夹\新书\繡像筆生花-全文整理.txt"
lines = io.open(FULL, encoding="utf-8").read().split("\n")
print("总行数", len(lines))
hui_any = re.compile(r"第\s*([0-9一二三四五六七八九十百零兩两]{1,6})\s*[回回]")

idx = []
for i, ln in enumerate(lines[:600]):
    if hui_any.search(ln):
        idx.append(i)
print("前600行含回号行:", idx)
for i in range(0, min(len(lines), 140)):
    print(i, repr(lines[i][:70]))
