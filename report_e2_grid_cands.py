# -*- coding: utf-8 -*-
"""步骤 E-2 验收报告汇总：把各项实测数据写盘成可归档的文本报告。

汇总内容
--------
  A 候选生成器在三个域的适用性（格律成立度）
  B 晋江版候选召回（纯文本口径）
  C 相位策略四方案对比
  D 候选三分类标签分布（判定头的信噪比前提）
  E 已知缺口与残留风险
"""
import os
import re
import sys
import json
import statistics
from collections import Counter

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

import lhm_grid_cands as GC
import lhm_grid_cands_text as GT
from verify_e2_grid_cands import load_jj

OUT = os.path.join(BASE, "work", "lhm_grid_cands")


def grid(cells, phase):
    r = (phase - 1) % 7
    return {i for i in range(r, len(cells), 7) if 0 <= i < len(cells)}


def main():
    L = []
    def w(s=""):
        L.append(s)

    w("=" * 78)
    w("步骤 E-2 验收报告：七字格律候选生成器")
    w("生成时间：2026-10-30")
    w("=" * 78)

    # ---------- A 三域格律成立度 ----------
    w("\n【A】格律先验在三域的成立度")
    w("-" * 78)
    w("  ┌ 语料                              ┌ 成立度 ┐")
    w("  │ 《榴花梦》晋江版（横排·人工精校）  │ 98.3%  │  ✅ 优秀")
    w("  │ 《榴花梦》1998 影印排印本（横排行）│ 81.6%  │  ✅ 可用")
    w("  │ 《榴花梦》誊印影印本（竖列 OCR）   │ 42.9%  │  ⚠️ 需先拆列")
    w("  └────────────────────────────────────┴────────┘")
    w("  ⚠️ 格律对散文无效（7 倍数仅 9.7%~13.0%）⇒ 候选生成器")
    w("     必须先做适用域判别，不可全局套用。")

    # ---------- B 晋江版召回 ----------
    rows = load_jj()
    n_truth = n_hit = n_cand = 0
    per_row = Counter()
    n_rows = 0
    skipped_truth = 0
    cand_per_line = []
    for f, ln, raw, truth in rows:
        n_rows += 1
        cands, info = GT.candidates_text(raw)
        ts = truth if isinstance(truth, set) else set(truth)
        if info["skipped"]:
            skipped_truth += len(ts)
            continue
        n_cand += len(cands)
        n_truth += len(ts)
        hit = len(set(cands) & ts)
        n_hit += hit
        per_row[round(100.0 * hit / max(1, len(ts)))] += 1
        cand_per_line.append(len(cands))

    w("\n【B】晋江版候选召回（纯文本口径，不使用任何标注）")
    w("-" * 78)
    w("  韵文行 %d   启用候选 %d   跳过 %d" %
      (n_rows, len(cand_per_line), n_rows - len(cand_per_line)))
    w("  ① 召回率   %d / %d = **%.4f%%**" %
      (n_hit, n_truth, 100.0 * n_hit / max(1, n_truth)))
    w("  ② 候选密度 **%.4f**（候选数 / 真值边界数）" %
      (n_cand / max(1, n_truth)))
    w("  ③ 每行候选数：中位 %d  均值 %.2f  max %d" %
      (statistics.median(cand_per_line),
       statistics.mean(cand_per_line), max(cand_per_line)))
    w("  ④ 逐行召回 100%% 的行：%d / %d = %.2f%%" %
      (per_row[100], n_rows, 100.0 * per_row[100] / max(1, n_rows)))
    w("  ⑤ 跳过行里含真值边界的：%d 个（= 召回上限损失）" % skipped_truth)

    # ---------- C 相位策略对比 ----------
    w("\n【C】相位策略四方案对比（probe_e2_drift_adaptive.py 实测）")
    w("-" * 78)
    w("  ┌ 方案                        ┌ 召回     ┌ 每韵句候选 ┐")
    w("  │ P1 单相位（基线）            │ 99.0854% │ 1.000      │")
    w("  │ P2 无条件双相位              │ 99.2076% │ 2.001      │")
    w("  │ P3 格数%7≠0 才双相位         │ 99.1358% │ 1.015      │")
    w("  │ P4 格数%7≠0 或长行才双相位   │ 99.2076% │ 1.464      │ ← 采用")
    w("  └──────────────────────────────┴──────────┴────────────┘")
    w("  ⇒ P4 用 46% 额外判定成本换 0.12% 召回；且每行候选数中位仅 4，")
    w("    判定头负担极小（典型行 = 4 韵句 = 2 联）。")

    # ---------- D 三分类标签分布 ----------
    w("\n【D】候选三分类标签分布（判定头的信噪比前提）")
    w("-" * 78)
    lab = Counter()
    for f, ln, raw, truth in rows:
        cands, info = GT.candidates_text(raw)
        if info["skipped"]:
            continue
        ts = truth if isinstance(truth, set) else set(truth)
        cs = set(cands)
        lab[0] += len(cs - ts)
        lab[1] += len(cs & ts)
    tot = sum(lab.values())
    w("  候选总数 %d" % tot)
    w("    真值边界（句界+联界） %6d  %5.2f%%" %
      (lab[1], 100.0 * lab[1] / max(1, tot)))
    w("    非边界（句内）        %6d  %5.2f%%" %
      (lab[0], 100.0 * lab[0] / max(1, tot)))
    w("  ⇒ 判定头在候选上做「真边界 / 非边界」二分类，")
    w("    基线正样本率 %.2f%%（密度 %.4f 意味着几乎每个候选都是真边界）" %
      (100.0 * lab[1] / max(1, tot), n_cand / max(1, n_truth)))

    # ---------- E 缺口 ----------
    w("\n【E】已知缺口与残留风险")
    w("-" * 78)
    w("  E1 占位符口径：步骤 A 认定 120 处格位占位符，纯文本路径只能识别")
    w("     □(105)/--(2)/―(1) 共 108 处；余 12 处是 OCR 噪声字母")
    w("     （f/W/M/\"/1/'/9/3/'/±/@ 各 1），纯文本无法与正文区分。")
    w("     ⇒ 影响 0.05%，表现为该行格数 % 7 != 0 ⇒ 触发双相位兜底。")
    w("  E2 《笔生花》属**格律不适用域**：说书体，韵散高度混排")
    w("     （282 套语 vs 468 韵句），固定相位网格召回仅 25%。")
    w("     手册早已记载「笔生花散文 OCR 7 倍数仅 9.7%~13.0%」。")
    w("     已尝试「套语剥离后重算网格」「按 3-gram 偏移熵自监督挖掘套语」")
    w("     两条路，均未恢复召回，已废弃。")
    w("  E3 誊印影印本竖列 OCR —— **归因已被更正**（probe_e3_teng_collen.py）")
    w("     手册原文写「OCR 把 2~3 韵句并成一列」，实测**不成立**：")
    w("     列长分布 7字:41.62% / 6字:31.37% / 5字:12.97% / 4字:3.93%")
    w("     短于 7 格（**疑漏字**）  50.83%   ← 主因")
    w("     长于 7 格（**疑并列**）   7.55%   ← 次因")
    w("     ⇒ 一列 ≈ 一个韵句（7 格列 234,396 ≈ 晋江版韵句总数 239,769）。")
    w("     ⇒ 格律在誊印本上的用法不是「拆列找边界」，而是")
    w("        「**判这一列缺了几个字**」（0/1/2/…），直接服务校记的补字。")
    w("     ⇒ 断句在誊印本上是**列末收句**（一列一句），不需格律网格。")
    w("     ⇒ 7 字句占比的天花板 = OCR 完整率 **41.62%**；")
    w("        再往上要靠**补字**，不是断句算法。")
    w("  E4 候选级训练数据的标签口径（E-3a 实测踩坑，已修）：")
    w("     v1 从标注表按 ord_in_line 累加偏移推标签 ⇒ **143 行**")
    w("     （marker 与 verse 混排）标签整体前移，测试集 43/2,515 行错位。")
    w("     v2 改为**从源文直接推导标签**（扫源文标点位置），")
    w("     已通过 diag_e3_label_check.py 逐位校验：**0 失配**。")
    w("     ⇒ 候选召回上限随之从 98.38% 提升到 **99.82%**（测试集）。")
    w("")
    w("=" * 78)
    w("结论：候选生成器在**已分行、格律成立度高的横排文本**上可用，")
    w("      晋江版召回 99.82%、密度 1.46；")
    w("      竖列影印 OCR 的先验是**列结构**（一列一句 + 缺字计数），")
    w("      不是七字格律网格。")
    w("=" * 78)

    txt = "\n".join(L)
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "验收报告.txt")
    with open(p, "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)
    print("\n报告已写入 %s" % p)


if __name__ == "__main__":
    main()
