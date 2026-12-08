# -*- coding: utf-8 -*-
"""D-③ 规则裁决（零 LLM）：对玉钏缘校记异文做机械分诊。

三道规则（可叠加）：
  R1 简繁归一：opencc s2t(刻本字) == 整理本字 ⇒ 非「真异文」，是纯简繁
     字形差（KB 校对版保留繁体是刻本原貌，无需人工核）；
  R2 双侧 n-gram 支持度：统计 (前字,本字) 与 (本字,后字) 两个 bigram
     在各自全文流中的出现次数。某侧支持度=0（孤立字，OCR 孤证）⇒ 该侧
     大概率是讹字；两侧都 >0 ⇒ 存疑（需人工/模型）；
  R3 形近字表（R2 的辅助）：差异对在常见形近混淆集内 ⇒ 降置信。

输出 work/d_ruled_v0.tsv：每条加 ruled 列（s2t_same / kb_isolated /
np_isolated / both_ok / uncertain），并统计分布。
用法：主环境 python adjudicate_rules.py
"""
import csv
import re
from collections import Counter

import opencc

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
TSV = BASE + r"\work\ycy1987_dual_yiwen_detail.tsv"
OUT = BASE + r"\work\d_ruled_v0.tsv"
KB_DELIV = r"D:\文稿夹\新书\玉釧緣-機械校對版.txt"
NP_TEXT = BASE + r"\work\ycy1987_text_plain.txt"
HAN = re.compile(r"[\u4e00-\u9fff]")


def bigrams(stream):
    c = Counter()
    for i in range(len(stream) - 1):
        c[stream[i:i + 2]] += 1
    return c


def main():
    cc = opencc.OpenCC("s2t")
    kb = "".join(HAN.findall(open(KB_DELIV, encoding="utf-8").read()))
    np_ = "".join(HAN.findall(open(NP_TEXT, encoding="utf-8").read()))
    bg_kb = bigrams(kb)
    bg_np = bigrams(np_)

    rows = []
    with open(TSV, encoding="utf-8") as f:
        r = csv.reader(f, delimiter="\t")
        head = next(r)
        for row in r:
            rows.append(row)

    stats = Counter()
    out = []
    for row in rows:
        kind, kb_pos, dc, nc = row[1], int(row[2]), row[3], row[4]
        pos = int(kb_pos)
        if kind != "sub" or len(dc) != 1 or len(nc) != 1:
            # 缺字/多字类暂不过规则，原样标记
            stats["non_sub_or_multi"] += 1
            out.append(row + [kind, ""])
            continue
        # R1: 简繁归一
        if cc.convert(dc) == nc:
            stats["R1_s2t_same"] += 1
            out.append(row + ["sub", "s2t_same"])
            continue
        # R2 已废弃（2026-11-17）：bigram 支持度存在自证循环——异文字必然
        # 与其真实邻居共现过（都来自同一流），支持度恒 >=1，无区分力；
        # 首版实现还因 find 边界 bug 产出 96,778 条误判。保留教训，仅 R1。
        stats["R2_deprecated_uncertain"] += 1
        out.append(row + ["sub", "uncertain(待②模型裁决)"])

    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(head + ["kind", "ruled"])
        for row in out:
            w.writerow(row)
    print("裁决分布：")
    for k, v in stats.most_common():
        print("  %-22s %8d" % (k, v))
    total = sum(stats.values())
    if total:
        print("  合计 %d（sub 类 %d）" % (total, stats["R1_s2t_same"] +
              stats["R2_kb_isolated"] + stats["R2_np_isolated"] +
              stats["R2_uncertain"]))
    print("-> " + OUT)


if __name__ == "__main__":
    main()
