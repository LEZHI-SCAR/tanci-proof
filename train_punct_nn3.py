# -*- coding: utf-8 -*-
"""标点恢复模型 v3：字符级 BiLSTM，**不依赖任何标点输入**。

设计修正（回应「不能把标点当作训练出的断句规律」的质疑）
--------------------------------------------------------
v2 的 prev 通道（前一句的标点）存在根本缺陷：
  * 训练时用**真实**前句标点做 teacher forcing
  * 推理时（《筆生花》影印本无标点）无从获得真值
  * 实测：prev=真值 句末 acc 0.9427；prev=全0 掉到 0.1896；
           诚实自举链稳定在 0.1838 —— 模型学成了「查表」而非「理解上下文」

v3 的做法：
  * **完全去掉 prev 通道**。模型只吃字符流，标点信息只能从
    字符序列本身（韵文节奏、对仗、句法）推断。
  * 双向 LSTM 的上下文窗口（±100 字符）本身就足以覆盖一个完整韵文段，
    交替规律可以从字符序列中学到，不靠显式的标点输入。
  * 仍然保留**句界二分类辅助头**（多任务），提升边界定位能力。
  * 训练时的输入是「去掉标点的纯字符流」—— 与推理时的输入形态**完全一致**，
    不存在训练/推理分布差异。

这是「标点恢复」（punctuation restoration）任务的标准做法：
  输入 = 无标点文本；输出 = 标点序列。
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


class PunctTaggerV3(nn.Module):
    def __init__(self, V, emb=160, hid=224, layers=2, dropout=0.25):
        super().__init__()
        self.emb = nn.Embedding(V, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hid, layers, batch_first=True,
                            bidirectional=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.head_type = nn.Linear(hid * 2, NL)
        self.head_bnd = nn.Linear(hid * 2, 2)

    def forward(self, x):
        o, _ = self.lstm(self.emb(x))
        o = self.drop(o)
        return self.head_type(o), self.head_bnd(o)


def load(tag):
    d = np.load(os.path.join(DATA, "%s.npz" % tag))
    return d["x"], d["y"]


def make_windows(x, y, T, B, shuffle=True, seed=0):
    n = len(x)
    nb = n // T
    win = np.arange(nb) * T
    if shuffle:
        np.random.default_rng(seed).shuffle(win)
    for i in range(0, nb, B):
        w = win[i:i + B]
        if len(w):
            yield w


@torch.no_grad()
def evaluate(model, x, y, T=200, B=64):
    """**完全无标点输入**的评估 —— 与推理条件一致。"""
    model.eval()
    n = len(x)
    prob = np.zeros((n, NL), dtype=np.float32)
    bprob = np.zeros((n, 2), dtype=np.float32)
    ov = 64
    step = T - ov
    for s in range(0, n, step):
        e = min(n, s + T)
        if e - s < 8:
            break
        L = e - s
        xb = torch.from_numpy(x[s:e].reshape(1, L).astype(np.int64))
        lt, lb = model(xb)
        pt = F.softmax(lt[0], dim=-1).numpy()
        pbb = F.softmax(lb[0], dim=-1).numpy()
        lo = 0 if s == 0 else ov // 2
        hi = L if e == n else L - ov // 2
        prob[s + lo:s + hi] = pt[lo:hi]
        bprob[s + lo:s + hi] = pbb[lo:hi]
    pred = prob.argmax(axis=1)
    gold = y
    acc = float((pred == gold).mean())
    gb = (gold > 0)
    pb2 = (bprob.argmax(axis=1) == 1)
    tp = int((pb2 & gb).sum()); fp = int((pb2 & ~gb).sum()); fn = int((~pb2 & gb).sum())
    pr = tp / max(1, tp + fp); rc = tp / max(1, tp + fn)
    f1 = 2 * pr * rc / max(1e-9, pr + rc)
    type_acc = float((pred[gb] == gold[gb]).mean()) if gb.any() else 0.0
    both = int((pb2 & gb & (pred == gold)).sum())
    end_acc = both / max(1, int(gb.sum()))
    return {"acc": acc, "b_f1": f1, "type_acc": type_acc, "end_acc": end_acc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", type=int, default=160)
    ap.add_argument("--hid", type=int, default=224)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--T", type=int, default=200)
    ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--threads", type=int, default=18)
    ap.add_argument("--data", default="pdata", help="训练数据目录（pdata / pdata2 ...）")
    ap.add_argument("--out", default=os.path.join(BASE, "models", "punct_nn3.pt"))
    args = ap.parse_args()

    global DATA
    DATA = os.path.join(BASE, args.data)
    if not os.path.isdir(DATA):
        raise SystemExit("数据目录不存在: %s" % DATA)

    torch.set_num_threads(args.threads)
    torch.manual_seed(1234)
    np.random.seed(1234)

    vocab = json.load(open(os.path.join(DATA, "vocab.json"), encoding="utf-8"))
    V = len(vocab)
    xtr, ytr = load("train")
    xte, yte = load("test")
    print("train %d  test %d  vocab %d" % (len(xtr), len(xte), V))

    model = PunctTaggerV3(V, args.emb, args.hid, args.layers)
    print("参数 %.1fM （无标点输入通道）" % (sum(p.numel() for p in model.parameters()) / 1e6))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    wt = torch.ones(NL); wt[0] = 0.25
    lossf_t = nn.CrossEntropyLoss(weight=wt)
    lossf_b = nn.CrossEntropyLoss()
    nb = len(xtr) // args.T // args.B
    total = args.epochs * nb
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total, pct_start=0.15)

    step = 0; t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        run = 0.0; cnt = 0
        for w in make_windows(xtr, ytr, args.T, args.B, seed=ep):
            offs = np.arange(args.T)
            flat = (w[:, None] + offs[None, :]).reshape(-1)
            xb = torch.from_numpy(xtr[flat].reshape(len(w), args.T).astype(np.int64))
            yb = torch.from_numpy(ytr[flat].reshape(len(w), args.T).astype(np.int64))
            lt, lb = model(xb)
            loss = (lossf_t(lt.reshape(-1, NL), yb.reshape(-1))
                    + 0.5 * lossf_b(lb.reshape(-1, 2), (yb > 0).long().reshape(-1)))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step < total - 1:
                sched.step()
            run += float(loss.detach()); cnt += 1; step += 1
            if cnt % 200 == 0:
                print("  ep%d %4d/%d loss %.4f %.0fs" % (ep, cnt, nb, run / cnt, time.time() - t0), flush=True)
        m = evaluate(model, xte, yte, args.T, args.B)
        print("[epoch %d] 留出《再生缘》(无标点输入) acc %.4f | 句界F1 %.4f | 类型acc %.4f | 端到端 %.4f"
              % (ep, m["acc"], m["b_f1"], m["type_acc"], m["end_acc"]), flush=True)
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        torch.save({"state": model.state_dict(),
                    "cfg": {"V": V, "emb": args.emb, "hid": args.hid,
                            "layers": args.layers, "ver": 3},
                    "data": args.data},
                   args.out)
    print("模型已存", args.out, "耗时 %.1f min" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
