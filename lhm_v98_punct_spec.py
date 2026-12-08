# -*- coding: utf-8 -*-
"""《榴花梦》1998 版标点规范分析：判定它是「韵文句读」还是「现代标点」。

背景：1998 版 vs 晋江版的标点互校中，「，-> 。」占了 87% 的差异。
初看像「一方标错」，但逐行查看后真相完全不同：

  1998 版（影印排印本）：
    '无数家人同喝彩，小姐春风上柳眉。此时要夺飞龙剑，倍觉留心十二分。'
    '柳腰辗转欺飞燕，玉体轻盈镇绣鞍。玉尖扯覆飞鱼袋，拽满彤弓展妙才，'
    —— 每行 4 句、每句 7 字；**每一句都有标点**；「，」「。」在句间交替；
       行末用「，」表示未完，用「。」表示段落收束。
    ==> 这是「韵文句读」规范：标点 = 韵句边界（7 字一句）。

  晋江版（人工精校）：
    '　　愚兄也为双龙剑，特至堂中禀二尊。却值闲谈犹未问，岂知吾妹亦同心。'
    —— 整段连排；标点按**语义**断句，一句可能 14 字或 28 字。
    ==> 这是「现代汉语标点」规范：标点 = 语义句界。

  结论：两者的标点**不是同一件事**，直接互校没有意义。
  但 1998 版的「每 7 字一句」是弹词最硬的体裁约束，
  可以直接作为**韵文句界**的高置信弱监督。

本脚本量化这个规律：
  1. 每句字数分布（是否恒为 7）
  2. 标点类型与位置的联合分布
  3. 与晋江版的标点密度对比
  4. 由此导出的「韵文句界」标签序列，可作为训练信号
"""
import os
import re
import glob
import sys
import json
import argparse
import collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"

RE_HAN = re.compile(r"[一-鿿]")
RE_PUNCT = re.compile(r"[，。！？；：、]")

try:
    import opencc
    CC = opencc.OpenCC("s2t")
except Exception:
    CC = None


def read(p):
    return open(p, encoding="utf-8", errors="ignore").read()


def _num(p):
    m = re.match(r"(\d+)", os.path.basename(p))
    return int(m.group(1)) if m else 9999


def s2t(s):
    return CC.convert(s) if CC else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(BASE, "work", "lhm_v98_punct_spec.json"))
    args = ap.parse_args()

    vdir = os.path.join(BASE, "work", "lhm_v98_vols")
    files = sorted(glob.glob(os.path.join(vdir, "v*.txt")))

    sent_len = collections.Counter()
    line_sent = collections.Counter()
    punct_pair = collections.Counter()
    line_end = collections.Counter()
    total_sent = 0
    total_han = 0

    for fp in files:
        raw = s2t(read(fp))
        for line in raw.split("\n"):
            line = line.strip()
            if not line:
                continue
            # 按标点切句
            segs, cur = [], []
            for c in line:
                if RE_PUNCT.match(c):
                    if cur:
                        segs.append(("".join(cur), c))
                        cur = []
                    else:
                        segs.append(("", c))
                elif RE_HAN.match(c):
                    cur.append(c)
                elif c == "\n":
                    continue
            if cur:
                segs.append(("".join(cur), ""))
            segs = [s for s in segs if s[0]]
            if not segs:
                continue
            line_sent[len(segs)] += 1
            for i, (t, p) in enumerate(segs):
                sent_len[len(t)] += 1
                total_sent += 1
                total_han += len(t)
                # 本句标点 + 下一句标点
                nxt = segs[i + 1][1] if i + 1 < len(segs) else ""
                punct_pair[(p, nxt)] += 1
            line_end[segs[-1][1]] += 1

    print("=== 1998 版句长分布（每句汉字数）===")
    for n, c in sent_len.most_common(12):
        print("  %2d 字 : %8d 句  (%.1f%%)" % (n, c, c * 100.0 / max(1, total_sent)))
    print("  总句数 %d，句均 %.2f 字" % (total_sent, total_han / max(1, total_sent)))

    print("\n=== 每行句数分布 ===")
    for n, c in line_sent.most_common(8):
        print("  %d 句/行 : %8d 行 (%.1f%%)" % (n, c, c * 100.0 / sum(line_sent.values())))

    print("\n=== 相邻句标点组合 (本句标点 -> 下一句标点) ===")
    for (a, b), c in punct_pair.most_common(12):
        print("  %-3s -> %-3s : %8d" % (a, b or "<行末>", c))

    print("\n=== 行末标点 ===")
    for p, c in line_end.most_common(6):
        print("  %-3s : %8d 行" % (p or "<无>", c))

    # ---- 晋江版对照 ----
    d = os.path.join(NEWBOOK, "榴花梦晋江版")
    jj_sent_len = collections.Counter()
    jj_total = 0
    for p in sorted(glob.glob(os.path.join(d, "*.txt")), key=_num):
        if "卷" not in os.path.basename(p):
            continue
        raw = s2t(read(p))
        cur = []
        for c in raw:
            if RE_PUNCT.match(c):
                if cur:
                    jj_sent_len[len(cur)] += 1
                    jj_total += 1
                    cur = []
            elif RE_HAN.match(c):
                cur.append(c)
            elif c in "\n\r　":
                if cur:
                    jj_sent_len[len(cur)] += 1
                    jj_total += 1
                    cur = []
        if cur:
            jj_sent_len[len(cur)] += 1
            jj_total += 1

    print("\n=== 晋江版句长分布 ===")
    for n, c in jj_sent_len.most_common(10):
        print("  %2d 字 : %8d 句 (%.1f%%)" % (n, c, c * 100.0 / max(1, jj_total)))
    print("  总句数 %d，句均 %.2f 字" % (jj_total, sum(k * v for k, v in jj_sent_len.items()) / max(1, jj_total)))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"v98_sent_len": {str(k): v for k, v in sent_len.items()},
                   "v98_line_sent": {str(k): v for k, v in line_sent.items()},
                   "v98_punct_pair": {"%s->%s" % k: v for k, v in punct_pair.items()},
                   "v98_line_end": dict(line_end),
                   "jj_sent_len": {str(k): v for k, v in jj_sent_len.items()},
                   "v98_total_sent": total_sent, "jj_total_sent": jj_total},
                  f, ensure_ascii=False, indent=1)
    print("\n-> %s" % args.out)


if __name__ == "__main__":
    main()
