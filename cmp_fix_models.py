# -*- coding: utf-8 -*-
"""对比：乱序语料训练的旧模型 vs 修复后语料训练的新模型。

在留出集《再生缘》上模拟成品口径的标点分布，看逗号/句号比例是否向
目标（逗号 ~57% / 句号 ~37%）收敛。
"""
import os, sys, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import numpy as np
import torch

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
torch.set_num_threads(4)

from train_punct_nn3 import PunctTaggerV3, NL, LABELS

CAND = [
    ("旧 BiLSTM (乱序语料)", os.path.join(BASE, "models", "punct_nn3.pt.corrupt_bak"), "pdata"),
    ("新 BiLSTM (修复语料)", os.path.join(BASE, "models", "punct_nn3_p2.pt"), "pdata2"),
]

for tag, path, data in CAND:
    if not os.path.exists(path):
        print("跳过（不存在）:", tag)
        continue
    d = torch.load(path, map_location="cpu", weights_only=False)
    cfg = d["cfg"]
    vocab = json.load(open(os.path.join(BASE, data, "vocab.json"), encoding="utf-8"))
    model = PunctTaggerV3(cfg["V"], cfg["emb"], cfg["hid"], cfg["layers"])
    model.load_state_dict(d["state"])
    model.eval()

    z = np.load(os.path.join(BASE, data, "test.npz"))
    x, y = z["x"], z["y"]
    N = 60000
    T = 200
    prob = np.zeros((N, NL), dtype=np.float32)
    bprob = np.zeros((N, 2), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, N, T):
            e = min(N, s + T)
            if e - s < 8:
                break
            xb = torch.from_numpy(x[s:e].reshape(1, e - s).astype(np.int64))
            lt, lb = model(xb)
            pt = torch.softmax(lt[0], dim=-1).numpy()
            pb = torch.softmax(lb[0], dim=-1).numpy()
            prob[s:e] = pt
            bprob[s:e] = pb
    y_eval = y[:N]
    gb = y_eval > 0
    pred = prob.argmax(axis=1)
    pb2 = bprob.argmax(axis=1) == 1
    tp = int((pb2 & gb).sum()); fp = int((pb2 & ~gb).sum()); fn = int((~pb2 & gb).sum())
    pr = tp / max(1, tp + fp); rc = tp / max(1, tp + fn)
    f1 = 2 * pr * rc / max(1e-9, pr + rc)
    type_acc = float((pred[gb] == y_eval[gb]).mean()) if gb.any() else 0.0
    both = int((pb2 & gb & (pred == y_eval)).sum())
    end_acc = both / max(1, int(gb.sum()))

    # 成品口径：句界处强制在 4 种标点中选
    forced = prob[:, 1:].argmax(axis=1) + 1
    c = collections.Counter()
    for i in range(N):
        c[LABELS[int(forced[i])]] += 1
    tot = sum(c.values()) or 1
    print("=== %s ===" % tag)
    print("  句界F1 %.4f | 类型acc %.4f | 端到端 %.4f" % (f1, type_acc, end_acc))
    print("  成品口径标点分布: " + "  ".join(
        "%s %.1f%%" % (k, v / tot * 100) for k, v in c.most_common(4)))
    print()
