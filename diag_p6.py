# -*- coding: utf-8 -*-
"""诊断 p6 塌缩：区分「数据问题」还是「模型问题」。

三个待查点：
1. pdata4 test 的标签分布是否正常（句界比例是否 ~12%）
2. p5 在 pdata4 test 上的表现
3. p6 在 pdata4 / pdata3 test 上的表现
"""
import os, sys, json
import numpy as np
import torch

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

import train_punct_bert as T
import train_punct_nn3

LAB = ["NONE", "，", "。", "？", "！"]


def load_split(data_dir, split):
    train_punct_nn3.DATA = data_dir
    x, y = T.load(split)
    return x, y


def eval_on(model_path, data_dir, split, limit, max_len=256, B=8):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(T.BERT_DIR)
    vocab = json.load(open(os.path.join(data_dir, "vocab.json"), encoding="utf-8"))
    enc = T.CharEncoder(vocab)
    x, y = load_split(data_dir, split)
    model = T.BertPunct(T.BERT_DIR)
    ck = torch.load(model_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["state"])
    m = T.evaluate(model, tokenizer, enc, x, y, max_len, B, limit=limit)
    return m


def label_dist(data_dir, split):
    x, y = load_split(data_dir, split)
    yy = np.asarray(y)
    c = np.bincount(yy[yy >= 0], minlength=5)
    tot = max(1, c.sum())
    print("  %s: n=%d  标签分布 %s" % (
        split, len(yy),
        "  ".join("%s=%.2f%%" % (LAB[i], 100.0 * c[i] / tot) for i in range(5))))
    return c


def main():
    print("=" * 66)
    print("1) pdata4 / pdata3 的 test 标签分布")
    print("=" * 66)
    for d in ("pdata3", "pdata4"):
        p = os.path.join(BASE, d)
        if not os.path.isdir(p):
            print("  (%s 不存在)" % d)
            continue
        print(" %s:" % d)
        label_dist(p, "test")
        label_dist(p, "train")

    print()
    print("=" * 66)
    print("2) 模型评测对比")
    print("=" * 66)
    rows = []
    for mp in ("models/punct_bert_p4.pt", "models/punct_bert_p5.pt", "models/punct_bert_p6.pt"):
        full = os.path.join(BASE, mp)
        if not os.path.exists(full):
            print("  %s 不存在，跳过" % mp)
            continue
        for d in ("pdata3", "pdata4"):
            dd = os.path.join(BASE, d)
            if not os.path.isdir(dd):
                continue
            try:
                m = eval_on(full, dd, "test", 60000)
                rows.append((mp, d, m))
                print("  %-22s @ %-7s acc %.4f | 句界F1 %.4f | 类型 %.4f | 端到端 %.4f"
                      % (mp, d, m["acc"], m["b_f1"], m["type_acc"], m["end_acc"]))
            except Exception as e:
                print("  %-22s @ %-7s 失败: %s" % (mp, d, e))


if __name__ == "__main__":
    main()
