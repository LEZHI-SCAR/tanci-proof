# -*- coding: utf-8 -*-
"""E-71 决定性实验：量化 ft 模型在裁决判据上的**记忆效应**。

背景（E-70 探针发现）：
  * D-② 裁决判据 = 「模型输出是否等于整理本正字 nc」；
  * B-full 训练集的 replace 段**标签就是整理本侧字**（= nc），
    位置公式与裁决的 rec_pos 完全相同；
  * 冒烟：170 条裁决中 **166 条落在 ft 训练集内**，ft→整 0.157 vs v4→整 0.030；
  ⇒ 若 ft 的「→整」来自**训练记忆**而非独立字形判断，
    则 ft 这一路裁决是**自证的**（与已废弃的 R2 bigram 同类错误）。

本实验（用现成裁图，零裁图成本）：
  从 train.txt 与 val.txt（5% 留出）各抽 N 张裁图，
  用同一套推理管道跑 ft 与 v4，统计 **P(输出 == 标签)**：
      若 ft 在 train 上远高于 val，而 v4 两者相近
      ⇒ 记忆效应坐实 ⇒ ft 不能作为「→整」判据的独立证据。

用法：副环境 python probe_e71_memorization.py [--n 400]
"""
import argparse
import csv
import os
import random
import sys
import time
from collections import Counter

import cv2
import numpy as np
from PIL import Image

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
import adjudicate_v3 as A  # noqa: E402  （复用 make_predictor/rec_all/norm_img）


def load_split(txt, n, seed):
    rows = []
    with open(txt, encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2 and p[0]:
                rows.append((p[0], p[1]))
    random.Random(seed).shuffle(rows)
    return rows[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--out", default=os.path.join(BASE, "logs",
                                                  "e71_memorization.json"))
    a = ap.parse_args()

    ds = os.path.join(BASE, "work", "ft_dataset")
    tr = load_split(os.path.join(ds, "train.txt"), a.n, 11)
    va = load_split(os.path.join(ds, "val.txt"), a.n, 22)
    print("train 抽 %d｜val 抽 %d" % (len(tr), len(va)), flush=True)

    pred_ft, ch_ft = A.make_predictor(os.path.join(BASE, "work", "ft_infer_best"))
    pred_v4, ch_v4 = A.make_predictor(os.path.join(BASE, "work", "ft_infer_v4"))
    print("推理模型就绪", flush=True)

    res = {}
    for name, rows in (("train(已训)", tr), ("val(留出)", va)):
        crops, labels = [], []
        miss = 0
        for fn, lab in rows:
            p = os.path.join(ds, fn)
            if not os.path.exists(p):
                miss += 1
                continue
            g = np.array(Image.open(p).convert("L"))
            if g.size == 0:
                miss += 1
                continue
            crops.append(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
            labels.append(lab)
        t0 = time.time()
        o_ft = A.rec_all(pred_ft, ch_ft, crops)
        o_v4 = A.rec_all(pred_v4, ch_v4, crops)
        n = max(1, len(labels))
        hit_ft = sum(1 for x, y in zip(o_ft, labels) if x == y)
        hit_v4 = sum(1 for x, y in zip(o_v4, labels) if x == y)
        empty_ft = sum(1 for x in o_ft if not x)
        empty_v4 = sum(1 for x in o_v4 if not x)
        print("【%s】n=%d（缺图 %d，%.0fs）"
              % (name, len(labels), miss, time.time() - t0), flush=True)
        print("   ft  P(输出==标签) = %.4f｜空输出 %d"
              % (hit_ft / n, empty_ft), flush=True)
        print("   v4  P(输出==标签) = %.4f｜空输出 %d"
              % (hit_v4 / n, empty_v4), flush=True)
        res[name] = dict(n=len(labels), miss=miss,
                         ft_acc=hit_ft / n, v4_acc=hit_v4 / n,
                         ft_empty=empty_ft, v4_empty=empty_v4)
        # 混淆：ft 输出 == 标签 的同时，v4 输出什么
        agree = sum(1 for x, y, l in zip(o_ft, o_v4, labels)
                    if x == y == l)
        print("   两模型都==标签：%d（%.4f）" % (agree, agree / n), flush=True)
        res[name]["both_acc"] = agree / n

    import json
    json.dump(res, open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n-> %s" % a.out)


if __name__ == "__main__":
    main()
