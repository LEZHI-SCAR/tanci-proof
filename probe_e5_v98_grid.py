# -*- coding: utf-8 -*-
"""步骤 E-5：候选生成器在 **1998 影印排印本**上的可用性验证。

════════════════════════════════════════════════════════════════════
为什么必须单独验
════════════════════════════════════════════════════════════════════
E-2 只在**晋江版**（人工精校、已分行、标点齐全）上验过候选生成器。
但生产链上要处理的是**1998 排印本**（横排行 OCR）与**誊印影印本**（竖列 OCR）：

  * 1998 排印本：一行 = 4 韵句 = 28 字（实测 73.89% 的行恰 28 字），
    格律成立度 81.6% ⇒ **与晋江版同构**，候选生成器**可能直接可用**。
  * 誊印影印本：一竖行 = 1 个韵句位 ⇒ 先验是列结构而非格律（见 E-4）。

E-2 的结论「候选生成器在已分行、格律成立度高的横排文本上可用」
**能不能覆盖 1998？本探针给答案。**

口径与 E-3 一致：
  * 真值 = **从源文直接推导**的标点位置（不依赖任何标注表）
  * 候选 = 纯文本路径 `GT.candidates_text`（不看标注）
  * 候选在**格位**上算，真值在**汉字流**上 ⇒ 用 `to_han_index` 换算
"""
import os
import re
import sys
import json
from collections import Counter, defaultdict

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

import lhm_grid_cands_text as GT

V98_DIR = r"D:\文稿夹\新书\榴花梦（1998版全十册）"
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
PUN_L2I = {"，": 1, "。": 2, "？": 3, "！": 4}
PUN_ALIAS = {",": "，", ".": "。", "!": "！", "?": "？"}


def source_punct_map(raw_line):
    """源文行 → (汉字流, {汉字下标: 标点标签})。标点挂在前一个字上。"""
    chars = []
    lab = {}
    for ch in raw_line:
        if HAN.match(ch):
            chars.append(ch)
        else:
            c = PUN_ALIAS.get(ch, ch)
            if c in PUN_L2I and chars:
                lab[len(chars) - 1] = PUN_L2I[c]
    return chars, lab


def main():
    files = sorted(f for f in os.listdir(V98_DIR) if f.endswith(".txt"))
    print("1998 排印本文件 %d 个" % len(files))

    n_line = 0
    n_skip = 0
    n_truth = 0
    n_hit = 0
    n_cand = 0
    per_len = defaultdict(lambda: [0, 0, 0])   # 行长 -> [行数, 真值, 命中]
    cand_per_line = []
    truth_recall_fail = []
    skipped_with_truth = 0

    for fn in files:
        with open(os.path.join(V98_DIR, fn), encoding="utf-8", errors="ignore") as f:
            for raw in f:
                raw = raw.rstrip("\n").rstrip("\r")
                chars, lab = source_punct_map(raw)
                if not chars:
                    continue
                n_line += 1
                cands_cell, info = GT.candidates_text(raw)
                if info["skipped"]:
                    n_skip += 1
                    if lab:
                        skipped_with_truth += len(lab)
                    continue
                s = GT.strip_punct(raw)
                cells, _n = GT.cells_of(s)
                cands = set()
                for ci in cands_cell:
                    hi = GT.to_han_index(cells, ci)
                    if hi >= 0:
                        cands.add(hi)
                truth = set(lab)
                n_cand += len(cands)
                n_truth += len(truth)
                hit = len(cands & truth)
                n_hit += hit
                L = len(chars)
                per_len[L][0] += 1
                per_len[L][1] += len(truth)
                per_len[L][2] += hit
                cand_per_line.append(len(cands))
                if hit < len(truth) and len(truth_recall_fail) < 8:
                    truth_recall_fail.append((fn, L, len(truth), hit,
                                             "".join(chars[:40])))

    import statistics
    print("\n【1998 影印排印本 · 候选生成器验收】")
    print("  行数 %d   启用候选 %d   跳过 %d (%.1f%%)"
          % (n_line, n_line - n_skip, n_skip, 100.0 * n_skip / max(1, n_line)))
    print("  ① 召回率   %d / %d = **%.4f%%**"
          % (n_hit, n_truth, 100.0 * n_hit / max(1, n_truth)))
    print("  ② 候选密度 **%.4f**" % (n_cand / max(1, n_truth)))
    if cand_per_line:
        print("  ③ 每行候选数：中位 %d  均值 %.2f  max %d"
              % (statistics.median(cand_per_line),
                 statistics.mean(cand_per_line), max(cand_per_line)))
    print("  ④ 跳过行里含真值边界的：%d 个（= 召回上限损失）" % skipped_with_truth)

    print("\n  【按行长分组】")
    for L in sorted(per_len):
        n, t, h = per_len[L]
        if n < 200:
            continue
        print("    %3d 字行：%7d 行  召回 %.4f%%  真值/行 %.2f  候选/行 %.2f"
              % (L, n, 100.0 * h / max(1, t), t / n, 0.0))

    if truth_recall_fail:
        print("\n  【漏召回样例（前8）】")
        for s in truth_recall_fail:
            print("    %s L=%d 真值%d 命中%d | %s" % s)


if __name__ == "__main__":
    main()
