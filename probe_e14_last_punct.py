# -*- coding: utf-8 -*-
"""**探针：1998 排印本的「行末韵句标点」到底可不可信？**

════════════════════════════════════════════════════════════════════
为什么必须先问这个
════════════════════════════════════════════════════════════════════
全书实测 `grid`（串列内部切点）段一致率只有 **1.15%** ⇒ 首要误差源。
根因：`build_lhm_teng3.py` 的 `verse_punct` **只收「非行末」韵句的标点**
（`if punct_file and not is_last`）⇒ grid 段的韵句**全是行末韵句** ⇒ 查不到标点
⇒ 内部切点一律落「，」⇒ 而底本里这些段多为「。」。

于是自然的修法是「**允许取行末韵句的标点**」。
但**行末标点的可靠性存疑**：1998 排印本每行固定 28 字 = 4 韵句，
行末韵句的标点由**排版切分**决定（手册 §4.33.9 坑②：
实测 V7「拽满彤弓展妙才」行末标「，」，按联体例应为「。」）。

⇒ 所以必须先做一个**独立检验**（不依赖被测对象）：
**同一段文本，在行末位置与非行末位置，标点是否一致？**
  * 一致率高 ⇒ 行末标点可信 ⇒ 可以用；
  * 一致率低 ⇒ 行末标点不可信 ⇒ 必须另想办法（不能直接抄）。
"""
import os
import re
import sys
import json
import time
import collections

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUT = os.path.join(BASE, "logs", "e14_last_punct_reliability.json")

PUNCT = "，。？！；：、"
HAN = re.compile(r"[㐀-䶿一-鿿]")


def main():
    t0 = time.time()
    from lhm_v98_marked import load_v98_verses_marked

    print("载入 1998 韵句（带标记）...", flush=True)
    verses = load_v98_verses_marked(verbose=True)

    # 收集：文本 -> [(韵句号, 标点, 是否行末)]
    by_text = collections.defaultdict(list)
    n_last = 0
    n_nonlast = 0
    for vv, item in enumerate(verses):
        pf = item[2]
        if not pf:
            continue
        txt = "".join(HAN.findall(item[1]))
        if not txt:
            continue
        last = bool(item[3])
        if last:
            n_last += 1
        else:
            n_nonlast += 1
        by_text[txt].append((vv, pf, last))

    print("  有文件内标点的韵句：行末 %d / 非行末 %d" % (n_last, n_nonlast))
    print("  唯一文本数：%d" % len(by_text))

    # ---- 核心检验：同一文本，行末 vs 非行末，标点是否一致 ----
    stat = collections.Counter()
    conf = collections.Counter()
    same_examples = []
    diff_examples = []
    for txt, lst in by_text.items():
        lasts = [(v, p) for v, p, l in lst if l]
        nonlasts = [(v, p) for v, p, l in lst if not l]
        if not lasts or not nonlasts:
            continue
        # 该文本在两侧都出现 ⇒ 可交叉验证
        stat["comparable_text"] += 1
        # 取最常见的非行末标点作为参照
        ref = collections.Counter(p for _, p in nonlasts).most_common(1)[0][0]
        for v, p in lasts:
            stat["last_verse"] += 1
            if p == ref:
                stat["same"] += 1
            else:
                stat["diff"] += 1
                conf[(ref, p)] += 1
            if len(same_examples) < 8 and p == ref:
                same_examples.append((txt, p))
            if len(diff_examples) < 12 and p != ref:
                diff_examples.append((txt, "非行末=" + ref, "行末=" + p))

    n_lv = max(1, stat["last_verse"])
    print("\n──── 行末标点可靠性（独立交叉验证）────")
    print("  同文本在行末与非行末**都**出现的文本数：%d" % stat["comparable_text"])
    print("  可交叉验证的行末韵句：%d" % stat["last_verse"])
    print("  ★ 标点一致：%d（%.2f%%）" % (stat["same"], 100.0 * stat["same"] / n_lv))
    print("  ★ 标点不一致：%d（%.2f%%）" % (stat["diff"], 100.0 * stat["diff"] / n_lv))
    if conf:
        print("  不一致的方向（非行末 → 行末）：")
        for (a, b), c in conf.most_common(8):
            print("    「%s」→ 行末标「%s」: %d" % (a, b, c))
    print("\n  一致的样例：")
    for t, p in same_examples:
        print("    %s … %s" % (t[:14], p))
    print("  不一致的样例：")
    for t, a, b in diff_examples:
        print("    %s … %s / %s" % (t[:14], a, b))

    # ---- 附加：行末标点的类型分布 vs 非行末 ----
    last_dist = collections.Counter()
    nonlast_dist = collections.Counter()
    for vv, item in enumerate(verses):
        pf = item[2]
        if not pf:
            continue
        (last_dist if item[3] else nonlast_dist)[pf] += 1
    print("\n  行末标点分布：%s" % dict(last_dist))
    print("  非行末标点分布：%s" % dict(nonlast_dist))

    res = {"stat": dict(stat), "conf": {"%s->%s" % k: v for k, v in conf.items()},
           "last_dist": dict(last_dist), "nonlast_dist": dict(nonlast_dist),
           "same_examples": same_examples, "diff_examples": diff_examples}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("\n-> %s  耗时 %.0fs" % (OUT, time.time() - t0))


if __name__ == "__main__":
    main()
