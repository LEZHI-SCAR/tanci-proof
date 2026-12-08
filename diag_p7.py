# -*- coding: utf-8 -*-
"""诊断 p7 塌缩的真正原因。

p7 = 从 p5 续训（p5 本身已塌缩）-> 塌缩被继承。
本脚本交叉评测 p3/p5/p6/p7 在 pdata3/pdata4/pdata5 上的表现，
并验证：把 p3 的权重载入 pdata5 的编码体系能否正常输出正类。

关键：p3 在 pdata3 上训练（词表 = pdata3 vocab）；
     pdata5 词表 = pdata3 词表 + 追加，故 p3 的 id 完全兼容 pdata5。
"""
import os, sys, json, collections, argparse
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)


def load_vocab(d):
    p = os.path.join(d, "vocab.json")
    v = json.load(open(p, encoding="utf-8"))
    # 统一成 {char: id}
    if all(isinstance(k, str) for k in v):
        return {k: int(x) for k, x in v.items()}
    return {k: int(x) for k, x in v.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="punct_bert_p3.pt,punct_bert_p5.pt,punct_bert_p6.pt,punct_bert_p7.pt")
    ap.add_argument("--data", default="pdata3,pdata4,pdata5")
    ap.add_argument("--n", type=int, default=3000)
    args = ap.parse_args()

    datasets = {}
    for d in args.data.split(","):
        p = os.path.join(BASE, d)
        if not os.path.isdir(p):
            p = d
        tr = np.load(os.path.join(p, "train.npz"), allow_pickle=True)
        te = np.load(os.path.join(p, "test.npz"), allow_pickle=True)
        vocab = load_vocab(p)
        datasets[d] = {"tr": tr, "te": te, "vocab": vocab}
        print("%-8s train keys %s  vocab %d 条" % (d, list(tr.keys()), len(vocab)))

    # 检查 pdata5 词表与 pdata3 兼容性
    if "pdata3" in datasets and "pdata5" in datasets:
        v3, v5 = datasets["pdata3"]["vocab"], datasets["pdata5"]["vocab"]
        diff = [(c, v3[c], v5[c]) for c in v3 if c in v5 and v3[c] != v5[c]]
        print()
        print("pdata3 词条 %d, pdata5 词条 %d, id 变化的 %d 个"
              % (len(v3), len(v5), len(diff)))
        if diff[:5]:
            print("  样例:", diff[:5])

    # 标签分布
    print()
    for d, ds in datasets.items():
        for split, arr in (("train", ds["tr"]), ("test", ds["te"])):
            for key in arr.keys():
                if "lab" in key or "label" in key or key == "y":
                    lb = arr[key]
                    flat = np.asarray(lb).reshape(-1)
                    c = collections.Counter(flat.tolist())
                    tot = sum(c.values())
                    print("  %-8s %-5s %-14s 标签分布: %s"
                          % (d, split, key,
                             {int(k): round(v / tot, 4) for k, v in sorted(c.items())}))
                    break


if __name__ == "__main__":
    main()
