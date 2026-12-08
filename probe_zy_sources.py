# -*- coding: utf-8 -*-
"""《再生缘》三源形态探测。

三个来源：
  A  再生缘-陈端生.txt        65 万字，简体，人工精校标点  -> 金标准
  B  NLC892-…再生緣 第N冊.txt  30 册，NLC 抄本 OCR
  C  CADAL0…再生緣全傳（X）.txt 124 册，全传影印 OCR

要回答：
  1. B / C 的版式（竖排？每页行数？每行列数？）
  2. B/C 与 A 的同源度（K-gram 命中率），取哪一版作对齐目标
  3. A 的正文章节边界（在哪切掉序言/作者介绍）
"""
import os
import re
import sys
import glob
import json
import collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"

try:
    import opencc
    CC = opencc.OpenCC("s2t")
except Exception:
    CC = None

RE_HAN = re.compile(r"[一-鿿]")


def read(p):
    return open(p, encoding="utf-8", errors="ignore").read()


def s2t(s):
    return CC.convert(s) if CC else s


def han(s):
    return "".join(c for c in s if "一" <= c <= "鿿")


def _num(p):
    m = re.search(r"(\d+)", os.path.basename(p))
    return int(m.group(1)) if m else 9999


def a_text():
    s = read(os.path.join(NEWBOOK, "再生缘-陈端生.txt"))
    return s


def b_files():
    d = os.path.join(NEWBOOK, "再生緣_NLC892_抄本")
    return sorted([p for p in glob.glob(os.path.join(d, "*.txt"))], key=_num)


def c_files():
    d = os.path.join(NEWBOOK, "再生緣全傳_CADAL_IA")
    return sorted([p for p in glob.glob(os.path.join(d, "*.txt"))], key=_num)


def main():
    A = a_text()
    # 找正文起点：第一章回目
    print("=== A: 再生缘-陈端生.txt ===")
    print("总长 %d 字" % len(A))
    for m in re.finditer(r"第[一二三四五六七八九十百零]+回", A):
        print("  回目 @%d: %s" % (m.start(), A[m.start():m.start() + 40].replace("\n", " ")))
        if m.start() > 20000:
            break

    print("\n=== B: NLC892 抄本 ===")
    bf = b_files()
    print("  %d 个 txt" % len(bf))
    for p in bf[:3]:
        raw = read(p)
        segs = re.split(r"=+\s*第\s*\d+\s*页\s*=+", raw)
        print("  %s: %d 页, %d 字" % (os.path.basename(p)[:36], len(segs), len(raw)))
        for i, s in enumerate(segs[1:4], 1):
            ls = [ln for ln in s.split("\n") if RE_HAN.search(ln)]
            if ls:
                print("     页%d: %d 行, 字数 %s" % (i, len(ls), [len(l) for l in ls][:6]))
                for l in ls[:2]:
                    print("        %s" % l[:46])

    print("\n=== C: CADAL 全传 ===")
    cf = c_files()
    print("  %d 个 txt" % len(cf))
    for p in cf[:3]:
        raw = read(p)
        segs = re.split(r"=+\s*第\s*\d+\s*页\s*=+", raw)
        print("  %s: %d 页, %d 字" % (os.path.basename(p)[:36], len(segs), len(raw)))
        for i, s in enumerate(segs[1:4], 1):
            ls = [ln for ln in s.split("\n") if RE_HAN.search(ln)]
            if ls:
                print("     页%d: %d 行, 字数 %s" % (i, len(ls), [len(l) for l in ls][:6]))
                for l in ls[:2]:
                    print("        %s" % l[:46])


if __name__ == "__main__":
    main()
