# -*- coding: utf-8 -*-
"""全链路消融实验：逐项叠加改进，测量标点分布的收敛过程。

  C0  现行基线（几何强制 + 旧先验）
  C1  + 底稿 v2（韵文感知切分 split_v4）
  C2  + 几何否决（模型 p(NONE) 高则合并）
  C3  + 先验校准（prior_calib）
  C4  + 体裁规则层（韵文切分 + 联句配对）

目标：《再生缘》基准 逗号56.6% 句号36.8% ？2.5% ！2.0% 句均长6.28 7字65.2%
"""
import os, sys, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import numpy as np
import torch
torch.set_num_threads(4)

import nn_infer
import verse_layer

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
TARGET = dict(comma=56.6, period=36.8, q=2.5, e=2.0, avglen=6.28, seven=65.2)


def stat(labeled):
    pc = collections.Counter(p for _, p in labeled if p)
    lc = collections.Counter(len(t) for t, _ in labeled)
    tt = sum(pc.values()) or 1
    return dict(
        comma=pc.get("，", 0)*100.0/tt,
        period=pc.get("。", 0)*100.0/tt,
        q=pc.get("？", 0)*100.0/tt,
        e=pc.get("！", 0)*100.0/tt,
        avglen=sum(k*v for k, v in lc.items())/tt,
        seven=lc.get(7, 0)*100.0/tt,
        short=sum(v for k, v in lc.items() if k <= 3)*100.0/tt,
        n=tt)


def show(label, s):
    print("%-34s 逗号%5.1f%% 句号%5.1f%% ？%4.1f%% ！%4.1f%% 句均长%6.2f 7字%5.1f%% <=3字%5.1f%%"
          % (label, s["comma"], s["period"], s["q"], s["e"],
             s["avglen"], s["seven"], s["short"]))


def main(npages=80, model="models/punct_nn3_p2.pt"):
    base = json.load(open(os.path.join(BASE, "work", "book_base.json"),
                          encoding="utf-8"))
    pages = [pg for pg in base["pages"]
             if pg["kind"] not in ("title", "toc", "portrait")][:npages]
    pred = nn_infer.NNPredictor(os.path.join(BASE, model))
    print("模型:", model, "后端:", pred.backend, "页数:", len(pages))
    vl = verse_layer.VerseSegmenter()

    allc = {}

    def collect(tag, labeled):
        allc.setdefault(tag, []).extend(labeled)

    for pg in pages:
        units = [(t, "") for t in pg["u"] if t]
        if not units:
            continue
        # C0/C1: 现行（几何强制，无否决、无先验）
        r = pred.predict_units(units, none_veto=2.0, use_prior=False)
        collect("C1 底稿v2 + 现行标点", r)

        # C2: + 几何否决
        r = pred.predict_units(units, none_veto=0.55, use_prior=False)
        collect("C2 +几何否决", r)

        # C3: + 先验校准
        r = pred.predict_units(units, none_veto=0.55, use_prior=True)
        collect("C3 +先验校准", r)

        # C4: + 体裁规则层
        r4 = vl.split(list(r))
        r4 = vl.assign(r4)
        collect("C4 +体裁规则层", r4)

    print()
    for tag in sorted(allc):
        show(tag, stat(allc[tag]))
    print("%-34s 逗号%5.1f%% 句号%5.1f%% ？%4.1f%% ！%4.1f%% 句均长%6.2f 7字%5.1f%%"
          % ("《再生缘》基准", TARGET["comma"], TARGET["period"],
             TARGET["q"], TARGET["e"], TARGET["avglen"], TARGET["seven"]))


if __name__ == "__main__":
    main()
