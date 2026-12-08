# -*- coding: utf-8 -*-
"""**定位 `build_lhm_teng3.py --pair-mode lenient` 配对数异常的诊断脚本**。

现象：
  脚本实跑         → 「联配对 lenient：10 对（覆盖 3.2% 的正文列）」
  独立复算         → lenient 1,706 对 / strict 415 对

本脚本**完全复刻** `stage_punct` 的数据路径（载入同一 BASE_JSON、同一
`--limit` 页数、同一 `by_file` 分组、同一 `chars`/`spans` 构造），
然后**逐步打印**：
  * `k`（列类型）的取值分布 —— 确认「正文列」到底是哪些 k；
  * `n_col_total`（脚本用来算覆盖率的分母）；
  * `is_seven` / `is_vslot` 的命中数；
  * 两套判据各自的配对数。

判别两种可能：
  (A) 数据路径不同（页数/分组/列文本构造不一致）⇒ 复算才是对的，脚本错了；
  (B) 判据函数在脚本内的调用上下文不同（`rules` 实例 / `VERSE_LEN` / 变量遮蔽）。

用法：
    python diag_e7_pair_bug.py [--limit 300]
"""
import os
import sys
import re
import json
import collections

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
BASE_JSON = os.path.join(BASE, "work", "lhm_teng_base2.json")
HAN = re.compile(r"[一-鿿]")
VERSE_LEN = 7


def main():
    limit = 300
    for a in sys.argv[1:]:
        if a.startswith("--limit"):
            limit = int(a.split("=")[1]) if "=" in a else int(sys.argv[sys.argv.index(a) + 1])

    import build_lhm_teng3 as B
    import tanci_rules
    rules = tanci_rules.TanciRules()

    d = json.load(open(BASE_JSON, encoding="utf-8"))
    pages = d["pages"]
    if limit:
        pages = pages[:limit]
    print("底稿载入: %d 页" % len(pages))

    by_file = collections.OrderedDict()
    for pg in pages:
        by_file.setdefault(pg["f"], []).append(pg)
    print("文件数: %d" % len(by_file))

    kdist = collections.Counter()
    for fname, pgs in by_file.items():
        cols = []
        for pg in pgs:
            for t, k in zip(pg["u"], pg["k"]):
                cols.append((t, k))
                kdist[k] += 1
    print("k 分布（全部列）: %s" % dict(kdist))

    tot = collections.Counter()
    for fname, pgs in by_file.items():
        cols = []
        for pg in pgs:
            for t, k in zip(pg["u"], pg["k"]):
                cols.append((t, k))
        chars = []
        spans = []
        for t, k in cols:
            st = len(chars)
            chars.extend(HAN.findall(t))
            spans.append((st, len(chars) - 1, k))

        n = len(spans)
        n_col_total = sum(1 for (st, en, k) in spans if k in ("text", "t"))
        is_seven = [(k in ("text", "t") and (en - st + 1) == VERSE_LEN)
                    for (st, en, k) in spans]
        is_vslot = [(k in ("text", "t") and (en - st + 1) <= VERSE_LEN)
                    for (st, en, k) in spans]

        # ---- strict：完全复刻脚本 ----
        n_pair_strict = 0
        i = 0
        while i < n - 1:
            if is_seven[i] and is_seven[i + 1]:
                s1 = "".join(chars[spans[i][0]:spans[i][1] + 1])
                s2 = "".join(chars[spans[i + 1][0]:spans[i + 1][1] + 1])
                if rules.is_verse_pair(s1, s2):
                    n_pair_strict += 1
                    i += 2
                    continue
            i += 1

        # ---- lenient：完全复刻脚本 ----
        n_pair_len = 0
        i = 0
        while i < n - 1:
            if is_vslot[i] and is_vslot[i + 1]:
                s1 = "".join(chars[spans[i][0]:spans[i][1] + 1])
                s2 = "".join(chars[spans[i + 1][0]:spans[i + 1][1] + 1])
                if B.pair_lenient(s1, s2, rules):
                    n_pair_len += 1
                    i += 2
                    continue
            i += 1

        # ---- 不跳列的贪心版本（相邻列两两独立判定，不消耗配对）----
        n_len_nogreedy = 0
        for i in range(n - 1):
            if is_vslot[i] and is_vslot[i + 1]:
                s1 = "".join(chars[spans[i][0]:spans[i][1] + 1])
                s2 = "".join(chars[spans[i + 1][0]:spans[i + 1][1] + 1])
                if B.pair_lenient(s1, s2, rules):
                    n_len_nogreedy += 1

        tot["cols"] += n
        tot["col_total"] += n_col_total
        tot["is_seven"] += sum(is_seven)
        tot["is_vslot"] += sum(is_vslot)
        tot["strict"] += n_pair_strict
        tot["lenient"] += n_pair_len
        tot["lenient_nogreedy"] += n_len_nogreedy

        print("  %-34s 列 %4d | 正文列(k∈text,t) %4d | is_seven %4d | is_vslot %4d"
              " | strict %4d | lenient %4d | lenient(不跳列) %4d"
              % (fname.replace("_RapidOCRver_", "")[:34], n, n_col_total,
                 sum(is_seven), sum(is_vslot),
                 n_pair_strict, n_pair_len, n_len_nogreedy))

    print("-" * 100)
    print("合计：列 %d | 正文列 %d | is_seven %d | is_vslot %d"
          % (tot["cols"], tot["col_total"], tot["is_seven"], tot["is_vslot"]))
    print("配对：strict %d | lenient %d | lenient(不跳列) %d"
          % (tot["strict"], tot["lenient"], tot["lenient_nogreedy"]))
    print("覆盖率（脚本口径 2*n_pair/n_col_total）：")
    print("  strict  %.2f%%" % (100.0 * 2 * tot["strict"] / max(1, tot["col_total"])))
    print("  lenient %.2f%%" % (100.0 * 2 * tot["lenient"] / max(1, tot["col_total"])))


if __name__ == "__main__":
    main()
