"""从《再生缘》（已有点校标点）学习"标点前字"分布，用于断句决策。

《再生缘》原文带规范标点，是现成的标注语料。我们从中学习：
  - 逗号/顿号/分号/句号 前一字（及前二字）的统计分布
  - 句首常见字（不能作句末字的字）
这构成一个轻量、可解释的断句模型。
"""
import os, re, json
from collections import Counter, defaultdict

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
HAN = re.compile(r"[一-鿿]")


def build_punct_stats():
    from opencc import OpenCC
    cc = OpenCC("t2s")
    p = r"D:\文稿夹\新书\再生缘-陈端生.txt"
    t = open(p, encoding="utf-8").read()
    i = t.find("第一回")
    i = t.find("第一回", i + 10)
    seg = cc.convert(t[i:])
    seg = re.sub(r"[^一-鿿，。、：；！？]", "", seg)

    comma1 = Counter()    # 逗号前1字
    comma2 = Counter()    # 逗号前2字
    stop1 = Counter()     # 句末字
    start1 = Counter()    # 句首字
    punc_after = Counter()  # 字 X 后紧跟标点 P 的次数

    # 逐句扫描
    i = 0
    n = len(seg)
    while i < n:
        if seg[i] in "，。、：；！？":
            # 回看前 1-3 字
            pre = seg[max(0, i - 3):i]
            if pre:
                comma1[pre[-1]] += 1
                punc_after[pre[-1] + seg[i]] += 1
                if len(pre) >= 2:
                    comma2[pre[-2] + pre[-1]] += 1
            i += 1
            continue
        if seg[i] in "，。、：；！？":
            i += 1
            continue
        # 收集句首
        start1[seg[i]] += 1
        i += 1

    # 句末字：标点前的字（所有标点）
    for m in re.finditer(r"([一-鿿])([，。！？；])", seg):
        stop1[m.group(1)] += 1

    # 句首字：句号/问号/叹号之后
    for m in re.finditer(r"[。！？；]([一-鿿])", seg):
        start1[m.group(1)] += 1

    return comma1, comma2, stop1, start1


if __name__ == "__main__":
    c1, c2, s1, st1 = build_punct_stats()
    print("逗号前字 top20:", c1.most_common(20))
    print()
    print("句末字 top20:", s1.most_common(20))
    print()
    print("句首字 top20:", st1.most_common(20))
    json.dump({"comma1": dict(c1), "comma2": dict(c2),
               "stop1": dict(s1), "start1": dict(st1)},
              open(os.path.join(BASE, "punct_stats.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    print("saved punct_stats.json")
