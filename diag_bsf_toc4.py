# -*- coding: utf-8 -*-
"""打印机械校对版头部（目录区）结构"""
import re, io
FINAL = r"D:\文稿夹\新书\繡像筆生花-機械校對版.txt"
lines = io.open(FINAL, encoding="utf-8").read().split("\n")
for i in range(0, 130):
    print(i, repr(lines[i][:70]))
print("...")
for i in range(1480, 1560):
    print(i, repr(lines[i][:70]))
