# -*- coding: utf-8 -*-
"""决定性实验：隔离「几何约束」对标点分布的影响。

对比三种推理策略在同一底稿上的标点分布：
  S1  现行：几何边界强制断句（模型无否决权）
  S2  纯模型：完全不管几何，只看模型输出
  S3  混合：几何边界给「弱先验」，模型高置信可否决

目的：确认「逗号率 80%」到底来自几何约束，还是来自模型本身。
"""
import os, sys, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import numpy as np
import torch
import torch.nn.functional as F

import nn_infer

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
torch.set_num_threads(8)


def dist_of(labeled):
    c = collections.Counter(p for _, p in labeled if p)
    tt = sum(c.values())
    return {k: "%.1f%%" % (v*100.0/tt) for k, v in c.most_common()}


def main(npages=120):
    base = json.load(open(os.path.join(BASE, "work", "book_base.json"),
                          encoding="utf-8"))
    pages = [pg for pg in base["pages"]
             if pg["kind"] not in ("title", "toc", "portrait")][:npages]

    pred = nn_infer.NNPredictor(os.path.join(BASE, "models", "punct_nn3_p2.pt"))
    if not pred.ok:
        print("模型不可用")
        return
    print("后端:", pred.backend)

    s1 = collections.Counter(); s2 = collections.Counter(); s3 = collections.Counter()
    l1 = collections.Counter(); l2 = collections.Counter(); l3 = collections.Counter()

    for pg in pages:
        units = [(t, "") for t in pg["u"] if t]
        if not units:
            continue
        # ---- S1 现行：几何强制 ----
        r1 = pred.predict_units(units)
        for t, p in r1:
            s1[p] += 1; l1[len(t)] += 1

        # ---- 自行跑模型，拿到原始概率 ----
        ids = []
        spans = []
        for (t, _) in units:
            st = len(ids)
            ids.extend(pred.vocab.get(c, 0) for c in t)
            spans.append((st, len(ids) - 1))
        if not ids:
            continue
        prob, _ = pred._forward(ids)
        n = len(ids)
        LAB = ["NONE", "，", "。", "？", "！"]

        # ---- S2 纯模型：只在模型认为该断的地方断 ----
        buf = []; buf_len = 0
        for (st, en), (t, _) in zip(spans, units):
            buf.append(t); buf_len += len(t)
            k = int(prob[en].argmax())
            if k > 0:
                s2[LAB[k]] += 1; l2[buf_len] += 1
                buf = []; buf_len = 0
        if buf:
            s2["。"] += 1; l2[buf_len] += 1

        # ---- S3 混合：几何边界 + 模型可否决（p(NONE) 高则不断） ----
        NONE_TH = 0.60
        buf = []; buf_len = 0
        for (st, en), (t, _) in zip(spans, units):
            buf.append(t); buf_len += len(t)
            p_none = prob[en, 0]
            geo = True
            if p_none >= NONE_TH:
                geo = False
            if geo:
                k = int(prob[en].argmax())
                if k == 0:
                    k = 1          # 几何说断，模型说不断 -> 取「，」
                s3[LAB[k]] += 1; l3[buf_len] += 1
                buf = []; buf_len = 0
        if buf:
            s3["。"] += 1; l3[buf_len] += 1

    print("\n页数 %d" % len(pages))
    for lab, c, lc in (("S1 现行(几何强制)", s1, l1),
                        ("S2 纯模型", s2, l2),
                        ("S3 混合(几何可被否决)", s3, l3)):
        tt = sum(c.values())
        ch = sum(k*v for k, v in lc.items())
        print("%-22s 标点%d  逗号%.1f%% 句号%.1f%% ？%.1f%% ！%.1f%%  句均长%.2f"
              % (lab, tt, c.get("，",0)*100.0/tt, c.get("。",0)*100.0/tt,
                 c.get("？",0)*100.0/tt, c.get("！",0)*100.0/tt,
                 ch/tt))
        print("      7字句%.1f%%  1-2字%.1f%%  <=3字%.1f%%"
              % (lc.get(7,0)*100.0/tt, (lc.get(1,0)+lc.get(2,0))*100.0/tt,
                 sum(v for k, v in lc.items() if k<=3)*100.0/tt))
    print("\n《再生缘》基准：逗号56.6% 句号36.8% ？2.5% ！2.0%  句均长6.28  7字65.2%")


if __name__ == "__main__":
    main()
