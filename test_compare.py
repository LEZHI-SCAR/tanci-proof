# -*- coding: utf-8 -*-
"""快速对照实验：BiLSTM(v3) vs RoBERTa 在留出集上的实际表现。

目的
----
训练 RoBERTa 需 4+ 小时，必须先确认「值得」：
  * 若 RoBERTa 相对 BiLSTM 没有显著提升 -> 应改为改进特征/规则方案
  * 若提升显著 -> 耐心等训练完成

做法
----
不训练，只做**推理侧对照**：
  1. BiLSTM(punct_nn3.pt) 在留出《再生缘》上推理，算句界 F1 / 类型准确率
  2. 若已有 RoBERTa ckpt，同样推理对照
  3. 同时测「几何留白作为强约束」vs「纯模型」的差异

样本量取 2 万字（够判断量级，且 CPU 上 1~2 分钟）。
"""
import os, sys, json, time, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
N = 20000

d = np.load(os.path.join(BASE, "pdata", "test.npz"))
x, y = d["x"], d["y"]
vocab = json.load(open(os.path.join(BASE, "pdata", "vocab.json"), encoding="utf-8"))
inv = {}
for ch, i in vocab.items():
    inv.setdefault(i, ch)
LABELS = ["NONE", "，", "。", "？", "！"]

# 取前 N 个字，解码成字符与标签
chars = []
labels = []
for i in range(min(N, len(x))):
    ch = inv.get(int(x[i]), "")
    if ch == "\n":
        continue
    chars.append(ch)
    labels.append(int(y[i]))
print("评估样本: %d 字, 句界 %d" % (len(chars), sum(1 for l in labels if l > 0)))


def score(pred, gold, tag):
    m = [i for i in range(len(gold)) if gold[i] > 0]
    tp = sum(1 for i in m if pred[i] == gold[i] and gold[i] > 0)
    # 句界 F1
    pb = [i for i in range(len(gold)) if pred[i] > 0]
    gt = set(m); ps = set(pb)
    ip = len(gt & ps)
    prec = ip / max(1, len(ps)); rec = ip / max(1, len(gt))
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    # 类型准确率（只在真句界处）
    tacc = tp / max(1, len(m)) if m else 0.0
    print("  %-22s 句界F1 %.4f  精确 %.4f  召回 %.4f  类型准确 %.4f"
          % (tag, f1, prec, rec, tacc))
    return f1, tacc


def run_bilstm(ckpt):
    import torch, torch.nn.functional as F
    from train_punct_nn3 import PunctTaggerV3, NL
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    m = PunctTaggerV3(cfg["V"], cfg["emb"], cfg["hid"], cfg["layers"])
    m.load_state_dict(ck["state"]); m.eval()
    ids = [vocab.get(c, 0) for c in chars]
    T, ov = 200, 64
    prob = np.zeros((len(ids), NL), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(ids), T - ov):
            e = min(len(ids), s + T)
            if e - s < 4:
                break
            L = e - s
            xb = torch.from_numpy(np.array(ids[s:e], dtype=np.int64)).reshape(1, L)
            lt, _lb = m(xb)
            pt = F.softmax(lt[0], dim=-1).numpy()
            lo = 0 if s == 0 else ov // 2
            hi = L if e == len(ids) else L - ov // 2
            prob[s + lo:s + hi] = pt[lo:hi]
    return prob


def run_bert(ckpt):
    import torch, torch.nn.functional as F
    from train_punct_bert import BertPunct, encode_batch, BERT_DIR
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BERT_DIR)
    m = BertPunct(BERT_DIR)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["state"]); m.eval()
    prob = np.zeros((len(chars), 5), dtype=np.float32)
    T, ov = 256, 32
    with torch.no_grad():
        for s in range(0, len(chars), T - ov):
            e = min(len(chars), s + T)
            if e - s < 8:
                break
            labs = [0] * (e - s)
            ids, _l, hp = encode_batch(tok, chars[s:e], labs, T)
            it = torch.tensor([ids], dtype=torch.long)
            at = torch.ones(1, len(ids), dtype=torch.long)
            lt, _lb = m(it, at)
            pt = F.softmax(lt[0], dim=-1).numpy()
            for ci, h in enumerate(hp):
                if s + ci >= len(chars):
                    break
                prob[s + ci] = pt[h]
    return prob


print()
print("=== BiLSTM(v3, 无标点输入) ===")
t0 = time.time()
pb = run_bilstm(os.path.join(BASE, "models", "punct_nn3.pt"))
pred = pb.argmax(axis=1)
score(pred, labels, "原始 argmax")
# 几何约束版：这里没有几何信息，用「置信度阈值」近似
for th in (0.3, 0.5, 0.7):
    p2 = pb.copy()
    p2[p2[:, 0] < th, 0] = 0.0      # 抑制 NONE
    pr = p2.argmax(axis=1)
    score(pr, labels, "抑制NONE(th=%.1f)" % th)
print("  用时 %.0fs" % (time.time() - t0))

bc = os.path.join(BASE, "models", "punct_bert.pt.ckpt")
if os.path.exists(bc):
    print()
    print("=== RoBERTa (ckpt) ===")
    t0 = time.time()
    pr_ = run_bert(bc)
    score(pr_.argmax(axis=1), labels, "原始 argmax")
    for th in (0.3, 0.5, 0.7):
        p2 = pr_.copy()
        p2[p2[:, 0] < th, 0] = 0.0
        score(p2.argmax(axis=1), labels, "抑制NONE(th=%.1f)" % th)
    print("  用时 %.0fs" % (time.time() - t0))
else:
    print("\n(RoBERTa ckpt 尚未生成，step500 时落盘)")
