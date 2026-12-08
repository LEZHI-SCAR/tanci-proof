# -*- coding: utf-8 -*-
"""长行（>=10 字）切分点判定：韵脚分布熵实验。

问题
----
誊印本 OCR 把相邻两竖列拼成了一行（12/13/14 字行共 2.2 万条）。
要还原成两列，必须知道切点在哪。

判据：**弹词韵句末字押韵**
------------------------
七言弹词通篇押同一韵，韵句末字落在有限的韵母集合里。
若切点正确，则切出的第一段末字分布**高度集中**（熵低）；
若切点错误，则末字是随机汉字，分布分散（熵高）。

于是：对每种候选切法（如 12 字行切 6+6 / 7+5），
统计「第一段末字」的字符熵，熵最低者即为正解。
再按同韵字表互相验证（正字末字应是同一韵部的字）。
"""
import os
import re
import json
import math
import collections
import argparse

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
HAN = re.compile(r"[一-鿿]")


def entropy(counter):
    n = sum(counter.values())
    if n == 0:
        return 9.9
    return -sum((v / n) * math.log(v / n, 2) for v in counter.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base.json"))
    args = ap.parse_args()

    d = json.load(open(args.base, encoding="utf-8"))
    pages = d["pages"]
    bylen = collections.defaultdict(list)
    for p in pages:
        for t, k in zip(p["u"], p["k"]):
            if k != "t":
                continue
            n = len(HAN.findall(t))
            if n >= 8:
                bylen[n].append(t)
    print("长行长度分布:", {k: len(v) for k, v in sorted(bylen.items())})

    print("\n=== 各切法的『第一段末字』字符熵（越低越像韵脚）===")
    print("%-4s %6s  %s" % ("行长", "样本", "  ".join("切%d:%.3f" % (c, e)
                                  for c, e in [])))
    best_split = {}
    for n in sorted(bylen):
        if n < 10:
            continue
        rows = bylen[n][:4000]
        res = []
        for cut in range(3, n - 2):
            ends = collections.Counter()
            for t in rows:
                h = HAN.findall(t)
                if len(h) != n:
                    continue
                ends[h[cut - 1]] += 1
            if len(ends) < 5:
                continue
            res.append((entropy(ends), cut, ends))
        res.sort()
        if not res:
            continue
        best_split[n] = res[0][1]
        top = res[0]
        print("len=%-3d n=%-5d 最优切%d (熵%.3f)  次优切%d (熵%.3f)  末字top5: %s"
              % (n, len(rows), top[1], top[0],
                 res[1][1] if len(res) > 1 else -1,
                 res[1][0] if len(res) > 1 else 9.9,
                 top[2].most_common(5)))
    print("\n=== 结论 ===")
    for n in sorted(best_split):
        print("  %d 字行 -> 在第 %d 字后切" % (n, best_split[n]))
    with open(os.path.join(BASE, "work", "lhm_teng_split.json"), "w",
              encoding="utf-8") as f:
        json.dump(best_split, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
