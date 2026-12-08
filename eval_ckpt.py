# -*- coding: utf-8 -*-
"""评估现有 punct_bert 检查点在留出集上的真实能力，并模拟成品标点分布。

目的：判断「用当前模型重跑成品」是否会优于现有成品
（现有成品逗号 89.9% / 句号 9.7%，目标 57% / 37%）。
"""
import os, sys, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from train_punct_bert import CharEncoder, BertPunct, BERT_DIR, NL, LABELS, encode_batch
from train_punct_nn3 import load

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
torch.set_num_threads(16)

CKPT = os.path.join(BASE, "models", "punct_bert.pt.ckpt")
FINAL = os.path.join(BASE, "models", "punct_bert.pt")

path = FINAL if os.path.exists(FINAL) else CKPT
print("评估模型:", os.path.basename(path))

ck = torch.load(path, map_location="cpu", weights_only=False)
print("checkpoint step:", ck.get("step"), "| 是否成品:", path == FINAL)

tok = AutoTokenizer.from_pretrained(BERT_DIR)
vocab = json.load(open(os.path.join(BASE, "pdata", "vocab.json"), encoding="utf-8"))
enc = CharEncoder(vocab)
model = BertPunct(BERT_DIR)
model.load_state_dict(ck["state"])
model.eval()

x, y = load("test")
N = min(len(x), 40000)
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
        lab_chunk = y[s:e]
        ids, labs, head_pos = encode_batch(tok, chunk, lab_chunk, MAXLEN)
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

y_eval = y[:N]
m = valid & (y_eval >= 0)
pred = probs.argmax(axis=1)
gold = y_eval
gb = (gold > 0) & m
pb2 = (bprobs.argmax(axis=1) == 1) & m
acc = float((pred[m] == gold[m]).mean())
tp = int((pb2 & gb).sum()); fp = int((pb2 & ~gb).sum()); fn = int((~gb & pb2).sum())
tp = int((pb2 & gb).sum()); fn = int((~pb2 & gb).sum())
pr = tp / max(1, tp + fp); rc = tp / max(1, tp + fn)
f1 = 2 * pr * rc / max(1e-9, pr + rc)
type_acc = float((pred[gb] == gold[gb]).mean()) if gb.any() else 0.0
both = int((pb2 & gb & (pred == gold)).sum())
end_acc = both / max(1, int(gb.sum()))

print("\n=== 留出集《再生缘》指标 ===")
print("acc %.4f | 句界F1 %.4f | 类型acc %.4f | 端到端 %.4f" % (acc, f1, type_acc, end_acc))

# 模拟成品：在所有有效位上按「几何句界强制四选一」的方式看标点分布
forced = probs[:, 1:].argmax(axis=1) + 1
c = collections.Counter()
for i in np.nonzero(valid)[0]:
    c[LABELS[int(forced[i])]] += 1
tot = sum(c.values()) or 1
print("\n=== 模型预测的标点类型分布（成品口径）===")
for k, v in c.most_common():
    print("  %s %8d  %5.1f%%" % (k, v, v / tot * 100))

# 对照：留出集真值分布
cg = collections.Counter()
for i in np.nonzero(gb)[0]:
    cg[LABELS[int(gold[i])]] += 1
tg = sum(cg.values()) or 1
print("\n=== 留出集真值标点分布（目标基准）===")
for k, v in cg.most_common():
    print("  %s %8d  %5.1f%%" % (k, v, v / tg * 100))

# 预测为 NONE 的比例（模型倾向于「不标点」= 少断句）
none_rate = float((pred[m] == 0).mean())
print("\n模型判为「无需标点(NONE)」的比例: %.1f%%" % (none_rate * 100))
print("模型判为「有句界」的比例: %.1f%%  | 真值句界率: %.1f%%"
      % ((1 - none_rate) * 100, float(gb.sum()) / max(1, int(m.sum())) * 100))
