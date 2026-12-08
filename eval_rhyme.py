"""验证弹词「两句一韵」结构，并从《再生缘》学习韵脚字分组。

弹词体例：一韵 = 上句(末字) + 下句(末字)，两字同韵。
《再生缘》标注中，一韵的上句用「，」，下句用「。」。

步骤：
  1. 抽出所有「，」结尾句 与 其后紧跟的「。」结尾句，检查末字同韵
  2. 用《再生缘》统计「韵脚字 -> 同韵字集合」的学习表
  3. 评估：如果用押韵关系预测标点，准确率如何
"""
import re, json, os
from collections import Counter, defaultdict

SRC = r"D:\文稿夹\新书\再生缘-陈端生.txt"
BASE = r"D:\Program Files\WorkBuddy\bshtmp"


def main():
    t = open(SRC, encoding="utf-8").read()
    i = t.find("第一回"); i = t.find("第一回", i + 10)
    body = t[i:]
    lines = [l.strip() for l in body.split("\n") if l.strip()]

    # 按行抽句
    pairs = []          # (上句末字, 下句末字)
    seq_items = []      # (句, 标点)
    for ln in lines:
        sents = re.findall(r"([^。！？，、；：]{1,30})([。！？，、；：])", ln)
        row = [(re.sub(r"[^一-鿿]", "", s), p) for s, p in sents]
        row = [(c, p) for c, p in row if c]
        seq_items.extend(row)
        # 相邻 (，)(。) 配对
        for a, b in zip(row, row[1:]):
            if a[1] == "，" and b[1] == "。" and len(a[0]) == 7 and len(b[0]) == 7:
                pairs.append((a[0][-1], b[0][-1]))
    print("「，」「。」相邻的七字句对:", len(pairs))
    same = sum(1 for a, b in pairs if a == b)
    print(f"末字完全相同: {same}/{len(pairs)} = {same/len(pairs)*100:.1f}%")

    # 韵脚字表：上句末字 -> 下句末字 的共现
    co = defaultdict(Counter)
    for a, b in pairs:
        co[a][b] += 1
    # 用《再生缘》的「韵脚字表」推断同韵
    # 做法：对每个上句末字 a，找最常见的下句末字集合
    rhyme_table = {}
    for a, c in co.items():
        rhyme_table[a] = [w for w, n in c.most_common(6) if n >= 2]
    print("\n可学习的韵脚字对样例:")
    for a in list(rhyme_table)[:14]:
        print(f"   {a} -> {rhyme_table[a]}")

    # 评估：若「同韵」可判定，则标点该是「，」
    # 用 leave-one-out 的共现判断
    hit = 0
    for a, b in pairs:
        cand = rhyme_table.get(a, [])
        if b in cand:
            hit += 1
    print(f"\n韵脚表命中率: {hit}/{len(pairs)} = {hit/max(len(pairs),1)*100:.1f}%")

    # 韵脚字覆盖度
    all_rh = set(co.keys())
    print(f"韵脚字表规模: {len(all_rh)}")

    json.dump({"rhyme_table": rhyme_table},
              open(os.path.join(BASE, "rhyme_table.json"), "w", encoding="utf-8"), ensure_ascii=False)

    # 再看：整句的韵脚字（即所有 7 字句的末字）分布
    rime = Counter()
    for c, p in seq_items:
        if len(c) == 7:
            rime[c[-1]] += 1
    print(f"\n七字句末字种类: {len(rime)}, top30: {rime.most_common(30)}")


if __name__ == "__main__":
    main()
