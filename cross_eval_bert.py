# -*- coding: utf-8 -*-
"""BERT 标点模型交叉评测：p3 / p5 / p6 / p7 × pdata3 / pdata5。

目的：定位 p7 塌缩的根因。
关键事实：
  - pdata5 词表 = pdata3 词表 + 追加（id 变化 0 个）=> 完全兼容
  - embedding 是 21128（标准 BERT），与数据词表无关
  => 唯一变量是「从哪个 checkpoint 续训」

评测直接复用 train_punct_bert.py 的 evaluate()，避免逻辑漂移。
"""
import os, sys, json, argparse
import numpy as np
import torch

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="punct_bert_p3.pt,punct_bert_p5.pt,punct_bert_p6.pt,punct_bert_p7.pt")
    ap.add_argument("--data", default="pdata3,pdata5")
    ap.add_argument("--limit", type=int, default=20000)
    args = ap.parse_args()

    import train_punct_bert as T
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(os.path.join(BASE, "models", "bert"))

    data = {}
    for d in args.data.split(","):
        p = os.path.join(BASE, d)
        if not os.path.isdir(p):
            p = d
        # 优先用 test.npz；金标准目录只有 test.npz，没有 train.npz
        te_path = os.path.join(p, "test.npz")
        if not os.path.exists(te_path):
            te_path = os.path.join(p, "train.npz")
        te = np.load(te_path, allow_pickle=True)
        vocab = json.load(open(os.path.join(p, "vocab.json"), encoding="utf-8"))
        enc = T.CharEncoder(vocab)
        data[d] = (enc, te["x"], te["y"])

    print()
    print("=" * 78)
    print("交叉评测：模型 × 数据集")
    print("=" * 78)
    print("%-20s %-9s %8s %8s %8s %8s" % ("模型", "数据集", "acc", "句界F1", "类型acc", "端到端"))
    for m in args.models.split(","):
        mp = os.path.join(BASE, "models", m)
        if not os.path.exists(mp):
            print("%-20s  (缺失)" % m)
            continue
        ck = torch.load(mp, map_location="cpu", weights_only=False)
        for d in args.data.split(","):
            enc, x, y = data[d]
            model = T.BertPunct(T.BERT_DIR)
            model.load_state_dict(ck["state"])
            r = T.evaluate(model, tokenizer, enc, x, y, limit=args.limit)
            print("%-20s %-9s %8.4f %8.4f %8.4f %8.4f"
                  % (m, d, r["acc"], r["b_f1"], r["type_acc"], r["end_acc"]))


if __name__ == "__main__":
    main()
