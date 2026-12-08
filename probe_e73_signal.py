# -*- coding: utf-8 -*-
"""E-73：量化「字形更像 dc 还是 nc」这个判据**有没有信号**。

问题背景（E-72）：
  单字裁图被 resize 到 48×320（OCR 模型的**文本行**输入规格），
  单字只占约 1/7 宽度 ⇒ 大量 padding ⇒ 识别率低（真值命中率 ~25%）。
  ⇒ 先问：**在低识别率下，s_dc vs s_nc 的相对比较是否仍可用？**

评估设计（零裁图成本，用现成训练集裁图 + 标签）：
  对每一张有标签的裁图（label = 该图对应的**目标字**）：
      s_target = ctc_score(label)，s_other = ctc_score(随机干扰字)
      判「字形更像目标」⇔ s_target > s_other
  ⇒ 这是**可判分性**的上界测试：模型只要能分出目标字与干扰字，判据就有信号。

另外测 **真异文场景**的可行性：对 replace 段样本（label=整理本侧字），
  分别以「整理本字」和「刻本原字」为候选，比较判据能否偏向正确一方。
  ★ 训练集 replace 段的标签来自整理本 ⇒ 用它评估「偏向整理本」是自证的，
    只作为**上界参考**，不作为独立证据。

用法：副环境 python probe_e73_signal.py [--n 20000]
"""
import argparse
import csv
import json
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
import adjudicate_v3 as A  # noqa: E402
from probe_e72_verdict import ctc_single_score, logsoftmax, rec_logits  # noqa: E402

DICT = os.path.join(BASE, "paddleocr_repo", "ppocr", "utils", "ppocr_keys_v1.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--out", default=os.path.join(BASE, "logs", "e73_signal.json"))
    a = ap.parse_args()

    ds = os.path.join(BASE, "work", "ft_dataset")
    rows = []
    for split in ("train.txt", "val.txt"):
        p = os.path.join(ds, split)
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                q = line.rstrip("\n").split("\t")
                if len(q) >= 2 and q[0]:
                    rows.append((split, q[0], q[1]))
    random.Random(99).shuffle(rows)
    rows = rows[:a.n]
    print("抽样 %d 条" % len(rows), flush=True)

    pred, chars = A.make_predictor(os.path.join(BASE, "work", "ft_infer_v4"))
    cls_of = {c: i for i, c in enumerate(chars)}
    dict_chars = set(open(DICT, encoding="utf-8").read().split())
    pool = sorted(dict_chars)
    rnd = random.Random(5)

    crops, metas = [], []
    for split, fn, lab in rows:
        if lab not in cls_of:
            continue
        p = os.path.join(ds, fn)
        if not os.path.exists(p):
            continue
        g = np.array(Image.open(p).convert("L"))
        if g.size == 0:
            continue
        crops.append(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
        metas.append((split, fn, lab))
    print("可推理 %d｜开始推理" % len(crops), flush=True)

    t0 = time.time()
    logits = rec_logits(pred, chars, crops)
    print("推理完成 %.0fs" % (time.time() - t0), flush=True)

    st = Counter()
    hit_t = hit_o = 0
    margins = []
    for (split, fn, lab), lg in zip(metas, logits):
        if lg is None:
            continue
        lp = logsoftmax(lg)
        st["n"] += 1
        s_t = ctc_single_score(lp, cls_of[lab])
        # 干扰字：随机取一个不同于 label 的字典字
        while True:
            d = pool[rnd.randrange(len(pool))]
            if d != lab:
                break
        s_o = ctc_single_score(lp, cls_of[d])
        hit_t += (s_t > s_o)
        margins.append(s_t - s_o)
        # argmax 命中率（对照）
        txt = A.ctc_decode(lp.argmax(axis=1), chars)
        st["argmax_hit"] += (txt == lab)
        st["empty"] += (not txt)
        # split 细分
        st["n_" + split] += 1
        if s_t > s_o:
            st["pair_hit_" + split] += 1

    n = max(1, st["n"])
    m = sorted(margins)
    print("\n=== E-73 判据信号量化（v4，n=%d）===" % st["n"])
    print("  可判分性：s(真值) > s(干扰) 命中率 = %.4f" % (hit_t / n))
    print("  [对照] argmax 恰好命中真值 = %.4f｜空输出 = %.4f"
          % (st["argmax_hit"] / n, st["empty"] / n))
    print("  margin(s_t - s_o) 中位 %.3f｜p25 %.3f｜p75 %.3f"
          % (m[n // 2], m[n // 4], m[3 * n // 4]))
    for split in ("train.txt", "val.txt"):
        k = "n_" + split
        if st[k]:
            print("  %s：n=%d 成对判对率 %.4f"
                  % (split, st[k], st["pair_hit_" + split] / st[k]))
    res = dict(n=st["n"], pair_acc=hit_t / n,
               argmax_acc=st["argmax_hit"] / n, empty=st["empty"] / n,
               margin_median=m[n // 2])
    json.dump(res, open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("-> %s" % a.out)


if __name__ == "__main__":
    main()
