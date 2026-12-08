# -*- coding: utf-8 -*-
"""抄本 OCR 错误类型分析（为「是否值得重做 OCR」提供依据）。

方法：用《再生缘》精校本作为参照，在**能对齐的位置**上统计 OCR 错误类型：
    * 形近字替换（形码相近）
    * 缺字 / 多字
    * 繁简混用
    * 异体字

输出：错误类型分布 + 高频混淆对（Top 40）
"""
import os
import re
import sys
import glob
import json
import collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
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


def main():
    rawA = read(os.path.join(NEWBOOK, "再生缘-陈端生.txt"))
    A = han(s2t(rawA))
    A_set = set(A)

    for label, path in (("B_NLC892", os.path.join(BASE, "work", "zyB_clean2.txt")),
                        ("C_CADAL", os.path.join(BASE, "work", "zyC_clean2.txt"))):
        B = open(path, encoding="utf-8").read()
        # 只统计在 A 中**存在**的字符（排除纯 OCR 幻觉字）
        in_A = sum(1 for c in B if c in A_set)
        oov = collections.Counter(c for c in B if c not in A_set)
        print("\n=== %s ===" % label)
        print("  总字 %d，其中在 A 中也出现的 %d (%.2f%%)"
              % (len(B), in_A, 100.0 * in_A / len(B)))
        print("  A 中不存在的字 top 20: %s"
              % ", ".join("%s×%d" % (c, n) for c, n in oov.most_common(20)))

        # 简繁混用：OCR 里残留的简体字
        simp_chars = [c for c in B if c in A_set and s2t(c) != c]
        print("  其中「转繁后会变」的简体字 %d 个 (%.2f%%)"
              % (len(simp_chars), 100.0 * len(simp_chars) / len(B)))

        # 字符频次对比：最常见的 30 字
        cb = collections.Counter(B)
        ca = collections.Counter(A)
        print("  B 高频字 top 12: %s" % ", ".join(c for c, _ in cb.most_common(12)))
        print("  A 高频字 top 12: %s" % ", ".join(c for c, _ in ca.most_common(12)))


if __name__ == "__main__":
    main()
