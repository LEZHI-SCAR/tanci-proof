# -*- coding: utf-8 -*-
"""诊断：从《筆生花》成品里抽出卷首目次区的32 回联句，
再在正文中全文搜索每条联句的出现位置，作为回目锚点。"""
import re, sys, json, io
from collections import defaultdict

FINAL = r"D:\文稿夹\新书\繡像筆生花-機械校對版.txt"
OUT = r"D:\Program Files\WorkBuddy\bshtmp\work\bsf_toc.json"

lines = io.open(FINAL, encoding="utf-8").read().split("\n")
print("总行数", len(lines))

# ---- 1. 定位目次区 ----
# 目次区通常在开头几十行内，包含 "第一回" ... "第三十二回"
hui_re = re.compile(r"^\s*第\s*([0-9一二三四五六七八九十百零兩两]{1,6})\s*[回回]\s*$")
hui_any = re.compile(r"第\s*([0-9一二三四五六七八九十百零兩两]{1,6})\s*[回回]")

toc_idx = []
for i, ln in enumerate(lines[:400]):
    if hui_any.search(ln):
        toc_idx.append(i)
print("前400行含回号的行:", toc_idx[:60])
if toc_idx:
    print("--- 目次区样例 ---")
    for i in range(max(0, toc_idx[0] - 3), min(len(lines), toc_idx[-1] + 6)):
        print(i, repr(lines[i][:60]))

io.open(OUT, "w", encoding="utf-8").write(json.dumps({"n": len(lines)}, ensure_ascii=False))
