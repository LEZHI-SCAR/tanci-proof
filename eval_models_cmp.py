# -*- coding: utf-8 -*-
"""对比多个 RoBERTa 标点模型：留出集能力 + 模拟成品标点分布。

用法：
    python eval_models_cmp.py models/punct_bert_p3.pt models/punct_bert_p5.pt

每个模型按其 checkpoint 内记录的 data 目录取词表与留出集，
评估指标与 train_punct_bert.evaluate 保持一致：
    acc / 句界F1 / 类型acc / 端到端acc
并额外统计「预测标点类型分布」，用于判断重跑成品后的逗号/句号占比。
"""
import os, sys, json, collections
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
from train_punct_bert import CharEncoder, BertPunct, BERT_DIR, NL, LABELS, encode_batch
from train_punct_nn3 import load


def load_npz(data_dir, tag):
    d = np.load(os.path.join(data_dir, "%s.npz" % tag))
    return d["x"], d["y"]

torch.set_num_threads(16)
LIMIT = int(os.environ.get("EVAL_LIMIT", "12000"))


def eval_one(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    data_dir = ck.get("cfg", {}).get("data", "pdata")
    ddir = os.path.join(BASE, data_dir)
    vocab = json.load(open(os.path.join(ddir, "vocab.json"), encoding="utf-8"))
    enc = CharEncoder(vocab)
    tok = AutoTokenizer.from_pretrained(BERT_DIR)
    model = BertPunct(BERT_DIR)
    model.load_state_dict(ck["state"])
    model.eval()

    x, y = load_npz(ddir, "test")
    N = min(len(x), LIMIT)
    MAXLEN, STRIDE = 256, 224
    probs = np.zeros((N, NL), dtype=np.float32)
    bprobs = np.zeros((N, 2), dtype=np.float32)
    valid = np.zeros(N, dtype=bool)
    with torch.no_grad():
        for s in range(0, N, STRIDE):
            e = min(N, s + MAXLEN)
            if e - s < 8:
                break
            chunk = enc.chars(x[s:e])
            ids, labs, head_pos = encode_batch(tok, chunk, y[s:e], MAXLEN)
            ids_t = torch.tensor([ids], dtype=torch.long)
            attn_t = torch.ones(1, len(ids), dtype=torch.long)
            lt, lb = model(ids_t, attn_t)
            pt = F.softmax(lt[0], dim=-1).numpy()
            pb = F.softmax(lb[0], dim=-1).numpy()
            for ci, hp in enumerate(head_pos):
                if s + ci >= N:
                    break
                probs[s + ci] = pt[hp]
                bprobs[s + ci] = pb[hp]
                valid[s + ci] = True

    m = valid & (y[:N] >= 0)
    pred = probs.argmax(axis=1)
    gold = y[:N]
    gb = (gold > 0) & m
    pb2 = (bprobs.argmax(axis=1) == 1) & m
    tp = int((pb2 & gb).sum()); fp = int((pb2 & ~gb).sum()); fn = int((~pb2 & gb).sum())
    pr = tp / max(1, tp + fp); rc = tp / max(1, tp + fn)
    f1 = 2 * pr * rc / max(1e-9, pr + rc)
    acc = float((pred[m] == gold[m]).mean())
    type_acc = float((pred[gb] == gold[gb]).mean()) if gb.any() else 0.0
    both = int((pb2 & gb & (pred == gold)).sum())
    end_acc = both / max(1, int(gb.sum()))

    # 预测标点类型分布（句界处取 argmax 标签）
    lab_dist = collections.Counter()
    gold_dist = collections.Counter()
    for i in range(N):
        if not m[i]:
            continue
        if pred[i] > 0:
            lab_dist[LABELS[pred[i]]] += 1
        if gold[i] > 0:
            gold_dist[LABELS[gold[i]]] += 1
    tot_l = sum(lab_dist.values()) or 1
    tot_g = sum(gold_dist.values()) or 1

    print("\n===== %s (data=%s, vocab=%d) =====" % (os.path.basename(path), data_dir, len(vocab)))
    print("  留出集 N=%d" % N)
    print("  acc=%.4f  句界F1=%.4f  类型acc=%.4f  端到端=%.4f" % (acc, f1, type_acc, end_acc))
    print("  预测标点分布: " + "  ".join(
        "%s %.1f%%" % (k, v * 100.0 / tot_l) for k, v in lab_dist.most_common()))
    print("  真值标点分布: " + "  ".join(
        "%s %.1f%%" % (k, v * 100.0 / tot_g) for k, v in gold_dist.most_common()))
    return {"model": os.path.basename(path), "data": data_dir, "acc": acc, "b_f1": f1,
            "type_acc": type_acc, "end_acc": end_acc,
            "pred_dist": {k: round(v * 100.0 / tot_l, 1) for k, v in lab_dist.items()},
            "gold_dist": {k: round(v * 100.0 / tot_g, 1) for k, v in gold_dist.items()}}


if __name__ == "__main__":
    res = []
    for p in sys.argv[1:]:
        res.append(eval_one(p))
    out = os.path.join(BASE, "logs", "eval_models_cmp.json")
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n已写入", out)
