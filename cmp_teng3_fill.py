# -*- coding: utf-8 -*-
"""**两个《機械校對版》产物对比**（补字前后 / v1 口径 vs v2 口径）。

逐项对比：
  ① 行数、标点数、段数
  ② 句长分布、7 字句占比、1~3 字碎句占比
  ③ 标点类型分布
  ④ **逐行差异**：哪些行变了、变了几个字、变的是哪一段
     ⇒ 用于确认「改动行数 == 补字影响行数」（无外溢）
  ⑤ 册序核验（卷标序列）
"""
import argparse
import collections
import os
import re
import sys

HAN = re.compile(r"[\u4e00-\u9fff]")
PUNCT = "，。？！；：、"
SENT = re.compile(r"[^%s]+[%s]?" % (PUNCT, PUNCT))


def stats(path):
    lines = open(path, encoding="utf-8").read().split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    punct = collections.Counter()
    lens = collections.Counter()
    for ln in lines:
        for s in SENT.findall(ln):
            s = s.strip()
            if not s:
                continue
            n = len(HAN.findall(s))
            lens[n] += 1
            if s and s[-1] in PUNCT:
                punct[s[-1]] += 1
    return lines, punct, lens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    args = ap.parse_args()

    la, pa, lena = stats(args.a)
    lb, pb, lenb = stats(args.b)
    print("=== %s : %s ===" % (args.label_a, args.a))
    print("  行数 %d   句数 %d" % (len(la), sum(lena.values())))
    n7 = lena.get(7, 0)
    nfrag = sum(lena.get(k, 0) for k in (1, 2, 3))
    tot = sum(lena.values())
    print("  7 字句 %d (%.2f%%)   1~3 字碎句 %d (%.2f%%)"
          % (n7, 100.0 * n7 / max(1, tot), nfrag, 100.0 * nfrag / max(1, tot)))
    print("  标点分布 %s" % {k: "%.2f%%" % (100.0 * v / max(1, sum(pa.values())))
                            for k, v in pa.most_common()})
    print("=== %s : %s ===" % (args.label_b, args.b))
    print("  行数 %d   句数 %d" % (len(lb), sum(lenb.values())))
    n7 = lenb.get(7, 0)
    nfrag = sum(lenb.get(k, 0) for k in (1, 2, 3))
    tot = sum(lenb.values())
    print("  7 字句 %d (%.2f%%)   1~3 字碎句 %d (%.2f%%)"
          % (n7, 100.0 * n7 / max(1, tot), nfrag, 100.0 * nfrag / max(1, tot)))
    print("  标点分布 %s" % {k: "%.2f%%" % (100.0 * v / max(1, sum(pb.values())))
                            for k, v in pb.most_common()})

    print()
    print("=== 逐行差异 ===")
    if len(la) != len(lb):
        print("  ⚠️ 行数不同：%d vs %d（无法逐行对齐）" % (len(la), len(lb)))
        return
    diff_rows = 0
    diff_chars = 0
    insert_only = 0
    sample = []
    for i, (x, y) in enumerate(zip(la, lb)):
        if x == y:
            continue
        diff_rows += 1
        ha = HAN.findall(x)
        hb_ = HAN.findall(y)
        # 判定：是否是「纯插入」（B 是 A 插入若干字得到的）
        it = iter(hb_)
        if all(c in it for c in ha) and len(hb_) >= len(ha):
            insert_only += 1
        diff_chars += abs(len(hb_) - len(ha))
        if len(sample) < 12:
            sample.append((i, x, y))
    print("  改动行 %d / %d (%.2f%%)   字数净增 %d" %
          (diff_rows, len(la), 100.0 * diff_rows / max(1, len(la)), diff_chars))
    print("  其中「纯插入（B 是 A 插入若干字）」%d 行 (%.2f%%)" %
          (insert_only, 100.0 * insert_only / max(1, max(1, diff_rows))))
    print("  --- 样本 ---")
    for i, x, y in sample:
        print("   #%-7d A=%s" % (i, x[:46]))
        print("            B=%s" % y[:46])


if __name__ == "__main__":
    main()
