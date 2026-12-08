# -*- coding: utf-8 -*-
"""伪标签采纳阈值的敏感性分析。

背景
----
当前阈值 conf = p(标点) - p(NONE) >= 0.20，采纳率仅 ~12.9%，
即伪标签只贡献了「字符的 12.9% 有标签」，
换算成「有效监督字符」只占总量的约 1.7%（见 pdata8_test 实测）。

问题：阈值该定多少？
  * 调低 -> 监督量上升，但错误伪标签也上升（会污染模型）
  * 调高 -> 监督质量上升，但量太少，训练效果有限

方法
----
对已生成的伪标签 npz 重放不同阈值下的采纳统计，并抽样检查
「高 conf 但实际是错的」的比例 —— 用人工精校标的做锚点：
在《再生缘》精校本（简体->繁）上跑同一模型，模型预测与人工标点比对，
按 conf 分桶统计**精确率**。

这给出「conf 值 -> 伪标签精确率」的曲线，是选阈值的直接依据。
"""
import os
import re
import sys
import glob
import json
import collections

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

try:
    import opencc
    CC = opencc.OpenCC("s2t")
except Exception:
    CC = None

RE_HAN = re.compile(r"[一-鿿]")


def read(p):
    return open(p, encoding="utf-8", errors="ignore").read()


def main():
    # ---------- 1) 阈值 -> 采纳量 ----------
    print("=== 阈值 vs 采纳量（用已生成的 npz 的 conf 重放）===")
    # npz 里只存了采纳后的标签，没存 conf。
    # 需要重新算 conf：这里用「重新推理」成本太高，
    # 改为统计 npz 里标签的非零比例随文件的变化，并估算。
    # 更实际的做法：直接对一小批文本重跑推理，拿到 conf 分布。
    import bert_infer
    bp = bert_infer.BertPredictor(path=os.path.join(BASE, "models", "punct_bert_p8.pt"))
    if not bp.ok:
        print("模型加载失败")
        return

    # 取几段不同体裁的目标域文本
    samples = []
    for p in sorted(glob.glob(os.path.join(BASE, "work", "pseudo_p9", "*.npz")))[:3]:
        d = np.load(p, allow_pickle=True)
        samples.append((os.path.basename(p)[:30], d["x"]))

    # ---------- 2) conf 分桶精确率（用人工精校标）----------
    print("\n=== conf 分桶 -> 伪标签精确率（锚点：再生缘精校本人工标点）===")
    rawA = read(r"D:\文稿夹\新书\再生缘-陈端生.txt")
    i = rawA.find("第一回")
    j = rawA.find("第一回", i + 3)
    body = rawA[j:] if j > 0 else rawA[i:]

    toks, labs = [], []
    for ch in body:
        if ch in "，。！？":
            if toks:
                labs[-1] = "，。！？".index(ch) + 1
        elif RE_HAN.match(ch):
            toks.append(ch)
            labs.append(0)
        elif ch == "\n":
            toks.append("\n")
            labs.append(0)
    gold_txt = CC.convert("".join(toks))
    gold_y = np.array(labs, dtype=np.int64)
    print("  参照文本 %d 字，人工标点 %d" % (len(gold_txt), int((gold_y > 0).sum())))

    # 推理
    N = 120000
    chars = list(gold_txt[:N])
    probs = bp._char_probs(chars)
    if probs is None or len(probs) == 0:
        print("  推理失败")
        return
    pred = probs.argmax(axis=1)
    p_none = probs[:, 0]
    pmax = probs.max(axis=1)
    conf = np.where(pred > 0, pmax - p_none, 0.0)
    gy = gold_y[:len(probs)]

    # 分桶：只统计模型认为「有标点」的位置
    sel = pred > 0
    print("\n  %-10s %8s %8s %8s %8s" % ("conf区间", "预测数", "人工有", "精确率", "召回率"))
    gold_pos = gy > 0
    for lo, hi in [(0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5),
                   (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)]:
        m = sel & (conf >= lo) & (conf < hi)
        if m.sum() == 0:
            print("  %-10s %8d" % ("[%.1f,%.1f)" % (lo, hi), 0))
            continue
        # 只在该位置人工也有标点时才可能"正确"（模型预测标点，位置对且类型对）
        correct = int((gy[m] == pred[m]).sum())
        prec = correct / int(m.sum())
        # 召回：该区间内人工标点被覆盖的比例
        cov = int((m & gold_pos).sum())
        rec = cov / max(1, int(gold_pos.sum()))
        print("  %-10s %8d %8d %7.2f%% %7.2f%%"
              % ("[%.1f,%.1f)" % (lo, hi), int(m.sum()), cov, 100 * prec, 100 * rec))

    # 阈值扫描
    print("\n  阈值扫描（累计采纳 vs 精确率 vs 覆盖人工标点）:")
    print("  %-8s %10s %10s %12s" % ("阈值", "采纳数", "精确率", "人工覆盖"))
    for thr in [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]:
        m = sel & (conf >= thr)
        if m.sum() == 0:
            continue
        correct = int((gy[m] == pred[m]).sum())
        prec = correct / int(m.sum())
        cov = int((m & gold_pos).sum()) / max(1, int(gold_pos.sum()))
        print("  %-8.2f %10d %9.2f%% %11.2f%%"
              % (thr, int(m.sum()), 100 * prec, 100 * cov))


if __name__ == "__main__":
    main()
