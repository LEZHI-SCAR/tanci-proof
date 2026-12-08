# -*- coding: utf-8 -*-
"""《再生缘》繁/简体 A/B 评测集。

目的
----
用户强调：「繁体训练集应该有比简体训练集更高的重要性」。
但**从没量化过繁简差异对模型的影响**。
本脚本构造同一份《再生缘》精校标的**两个版本**：
    F_simp  简体（原始）
    F_trad  繁体（opencc s2t）
除字形外**完全同构**，因此模型在两者上的表现差异
就是「字形本身带来的影响」的纯净测量。

产物：work/evalF_simp.npz / work/evalF_trad.npz
"""
import os
import re
import sys
import json
import collections

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"

LABELS = ["NONE", "，", "。", "？", "！"]
RE_HAN = re.compile(r"[一-鿿]")
RE_PUNCT = re.compile(r"[，。！？]")

try:
    import opencc
    CC = opencc.OpenCC("s2t")
except Exception:
    CC = None


def read(p):
    return open(p, encoding="utf-8", errors="ignore").read()


def s2t(s):
    return CC.convert(s) if CC else s


def tokenize_labeled(s):
    """-> (字符流, 标签数组)。标点挂前一个字；标点字本身不入流。"""
    toks, labs = [], []
    for ch in s:
        if RE_PUNCT.match(ch):
            if toks:
                labs[-1] = LABELS.index(ch)
        elif RE_HAN.match(ch):
            toks.append(ch)
            labs.append(0)
        elif ch == "\n":
            toks.append("\n")
            labs.append(0)
    return toks, labs


def main():
    raw = read(os.path.join(NEWBOOK, "再生缘-陈端生.txt"))
    # 正文起点：第二处「第一回」
    i = raw.find("第一回")
    j = raw.find("第一回", i + 3)
    body = raw[j:] if j > 0 else raw[i:]

    toks, labs = tokenize_labeled(body)
    simp = "".join(toks)
    y = np.array(labs, dtype=np.int64)
    trad = s2t(simp)

    for name, txt in (("simp", simp), ("trad", trad)):
        p = os.path.join(BASE, "work", "evalF_%s.npz" % name)
        np.savez_compressed(p, chars=np.array(txt, dtype=object), y=y)
        han = sum(1 for c in txt if "一" <= c <= "鿿")
        print("%-5s -> %s  %d 字 (汉字 %d)  标点 %d"
              % (name, os.path.basename(p), len(txt), han, int((y > 0).sum())))

    # 繁简差异
    diff = sum(1 for a, b in zip(simp, trad) if a != b)
    print("\n繁简差异字 %d / %d = %.2f%%" % (diff, len(simp), 100.0 * diff / len(simp)))
    print("样本 对照:")
    for k in range(0, 60):
        if simp[k] != trad[k]:
            print("   %r -> %r" % (simp[k], trad[k]))


if __name__ == "__main__":
    main()
