"""从《再生缘》学习「弹词」体例的标点与段落模式。

《再生缘》是清代弹词，与《繡像筆生花》同体裁同代，标点已有点校。
要学的模式：
  1. 韵文：七言一句，句句押韵，句末用「。」或「，」（按韵换）
  2. 散文：段落内用「，」，段末用「。」
  3. 「。」「，」在不同句末字后的分布
  4. 问句「？」叹句「！」的触发字

输出：punct_model.json
"""
import os, re, json
from collections import Counter, defaultdict

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
SRC = r"D:\文稿夹\新书\再生缘-陈端生.txt"


def main():
    t = open(SRC, encoding="utf-8").read()
    i = t.find("第一回")
    i = t.find("第一回", i + 10)
    body = t[i:]
    # 去掉回目标题行
    lines = [l.strip() for l in body.split("\n")]
    lines = [l for l in lines if l and not re.match(r"^第[一二三四五六七八九十百零]+回", l)]
    print("段落数", len(lines))

    # 韵文 vs 散文：统计每段的字数与句长
    para_lens = Counter()
    verse_like = 0
    prose_like = 0
    verse_lens = Counter()
    all_sent = re.findall(r"[^。！？，、；：]*[。！？]", body)
    print("句数", len(all_sent))
    slen = Counter(len(re.sub(r"[^一-鿿]", "", s)) for s in all_sent)
    print("句长分布 top15:", slen.most_common(15))

    # 标点前字 -> 标点类型
    before_punct = defaultdict(Counter)
    for m in re.finditer(r"([一-鿿])([，。！？；：、])", body):
        before_punct[m.group(2)][m.group(1)] += 1
    for p in "，。！？；：、":
        c = before_punct[p]
        tot = sum(c.values())
        print(f"\n{p} (共{tot}) 前字 top12: ", c.most_common(12))

    # 句末字集合
    end_chars = Counter()
    for m in re.finditer(r"([一-鿿])[。！？]", body):
        end_chars[m.group(1)] += 1
    print("\n句末字 top25:", end_chars.most_common(25))

    # 问号前字
    q = Counter(m.group(1) for m in re.finditer(r"([一-鿿])[？]", body))
    print("\n问号前字 top20:", q.most_common(20))
    ex = Counter(m.group(1) for m in re.finditer(r"([一-鿿])[！]", body))
    print("\n叹号前字 top20:", ex.most_common(20))

    # 韵文句（7字）检测：连续7字句
    v7 = [s for s in all_sent if len(re.sub(r"[^一-鿿]", "", s)) == 7]
    print("\n7字句数", len(v7), "样例:", v7[:12])
    # 7字句末尾字分布（韵脚候选）
    rime = Counter(s[-1] for s in v7)
    print("7字句末字 top25:", rime.most_common(25))
    # 韵脚 + 标点关系
    vp = Counter()
    for s in re.findall(r"[^。！？，、；：]*[。！？，、；：]", body):
        clean = re.sub(r"[^一-鿿]", "", s)
        if len(clean) == 7:
            vp[s[-1]] += 1
    print("7字句标点分布:", vp.most_common())

    json.dump({
        "before_punct": {k: dict(v) for k, v in before_punct.items()},
        "end_chars": dict(end_chars),
        "q_before": dict(q),
        "ex_before": dict(ex),
        "rime_top": dict(rime.most_common(300)),
    }, open(os.path.join(BASE, "punct_model.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("\nsaved punct_model.json")


if __name__ == "__main__":
    main()
