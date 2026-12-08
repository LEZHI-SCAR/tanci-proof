# -*- coding: utf-8 -*-
"""字符级标点恢复模型（BiLSTM + CRF 简化版：softmax 逐字标注）。

架构：
  emb(V,192) -> BiLSTM(192,256,2层) -> Linear(512,5) -> softmax
  标签：NONE/，/。/？/！

为什么用序列标注而不是句级分类：
  弹词韵文的标点在段内严格交替（。→，→。→，），这依赖**跨句上下文**。
  句级分类器每次只看一句，无法建模「上一句是句号则本句该是逗号」这类规律；
  序列标注把整段韵文放进同一个上下文窗口，可以直接学到交替模式。

训练：CPU Adam，小批量，交叉熵（对 NONE 降权以平衡）。
"""
import os, sys, json, time, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
DATA = os.path.join(BASE, "pdata")
LABELS = ["NONE", "，", "。", "？", "！"]
NL = len(LABELS)


class PunctTagger(nn.Module):
    def __init__(self, V, emb=192, hid=256, layers=2, dropout=0.25):
        super().__init__()
        self.emb = nn.Embedding(V, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hid, layers, batch_first=True,
                            bidirectional=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hid * 2, NL)

    def forward(self, x):
        e = self.emb(x)
        o, _ = self.lstm(e)
        return self.out(self.drop(o))


def load(tag):
    d = np.load(os.path.join(DATA, "%s.npz" % tag))
    return d["x"], d["y"]


def make_batches(x, y, T, B, shuffle=True, seed=0):
    """把长序列切成 [n, T] 的窗口。"""
    n = len(x)
    nb = n // T
    idx = np.arange(nb * T).reshape(nb, T)
    if shuffle:
        np.random.default_rng(seed).shuffle(idx)
    for i in range(0, nb, B):
        j = idx[i:i + B]
        xb = x[j]; yb = y[j]
        yield xb, yb


def evaluate(model, x, y, T=256, B=32):
    model.eval()
    # 滑窗推理（留 64 token 重叠，取中心区）
    n = len(x)
    probs = np.zeros((n, NL), dtype=np.float32)
    ov = 64
    step = T - ov
    with torch.no_grad():
        for s in range(0, n, step):
            e = min(n, s + T)
            if e - s < 8:
                break
            chunk = x[s:e]
            L = len(chunk)
            xb = torch.from_numpy(chunk.reshape(1, L).astype(np.int64))
            logits = model(xb)[0]
            p = F.softmax(logits, dim=-1).numpy()
            # 只取可信区
            lo = 0 if s == 0 else ov // 2
            hi = L if e == n else L - ov // 2
            probs[s + lo:s + hi] = p[lo:hi]
    pred = probs.argmax(axis=1)
    gold = y
    acc = float((pred == gold).mean())
    # 句界识别（binary）
    pb = (pred > 0); gb = (gold > 0)
    tp = int((pb & gb).sum()); fp = int((pb & ~gb).sum()); fn = int((~pb & gb).sum())
    pr = tp / max(1, tp + fp); rc = tp / max(1, tp + fn)
    f1 = 2 * pr * rc / max(1e-9, pr + rc)
    # 类型准确率（在 gold 是句界的位置上）
    mask = gb
    type_acc = float((pred[mask] == gold[mask]).mean()) if mask.any() else 0.0
    # 端到端：边界且类型都对
    both = int((pb & gb & (pred == gold)).sum())
    end_acc = both / max(1, int(gb.sum()))
    return {"acc": acc, "b_f1": f1, "b_pr": pr, "b_rc": rc,
            "type_acc": type_acc, "end_acc": end_acc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", type=int, default=192)
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--B", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(BASE, "punct_nn.pt"))
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(1234)
    np.random.seed(1234)

    vocab = json.load(open(os.path.join(DATA, "vocab.json"), encoding="utf-8"))
    V = len(vocab)
    xtr, ytr = load("train")
    xte, yte = load("test")
    print("train %d  test %d  vocab %d" % (len(xtr), len(xte), V))

    model = PunctTagger(V, args.emb, args.hid, args.layers)
    nparam = sum(p.numel() for p in model.parameters())
    print("参数 %d (%.1fM)" % (nparam, nparam / 1e6))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    # NONE 占 85%，降权以免全预测 NONE
    w = torch.ones(NL)
    w[0] = 0.25
    lossf = nn.CrossEntropyLoss(weight=w)

    nb = len(xtr) // args.T // args.B
    total = args.epochs * nb
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total,
                                                pct_start=0.15)
    step = 0
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        run = 0.0; cnt = 0
        for xb, yb in make_batches(xtr, ytr, args.T, args.B, seed=ep):
            xb = torch.from_numpy(xb.astype(np.int64))
            yb = torch.from_numpy(yb.astype(np.int64))
            logits = model(xb)
            loss = lossf(logits.reshape(-1, NL), yb.reshape(-1))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step < total - 1:
                sched.step()
            run += float(loss); cnt += 1; step += 1
            if cnt % 200 == 0:
                print("  ep%d %4d/%d  loss %.4f  %.0fs"
                      % (ep, cnt, nb, run / cnt, time.time() - t0), flush=True)
        m = evaluate(model, xte, yte, args.T, args.B)
        print("[epoch %d] 留出《再生缘》 acc %.4f | 句界F1 %.4f | 类型acc %.4f | 端到端 %.4f"
              % (ep, m["acc"], m["b_f1"], m["type_acc"], m["end_acc"]), flush=True)
        torch.save({"state": model.state_dict(),
                    "cfg": {"V": V, "emb": args.emb, "hid": args.hid,
                            "layers": args.layers}}, args.out)

    print("模型已存", args.out, "耗时 %.1f min" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
