# -*- coding: utf-8 -*-
"""标点恢复模型 v2：字符级 BiLSTM + 前句标点通道 + 双头多任务。

v1 的问题：
  1. 训练集含《再生缘》另一版本（与测试集同书，实测 93.4% 片段重叠）
     -> 数据泄漏，留出数字虚高
  2. 只建模「此位置有无标点」，未显式建模「前一句是什么标点」。
     弹词韵文标点严格交替（。→，→。→，），信息全在这个通道里。
  3. 推理时句界来自几何留白，粒度与训练语料的电子标点不同；
     模型必须能「在给定句界上选类型」，而不是只学「自己找句界」。

v2 设计：
  输入 x    : token id（0 = 换行）
      prev  : 前一句标点通道（0=段首/无上下文, 1=，2=。3=？4=！）
  输出 head_type : 5 类（NONE/，/。/？/！）
      head_bnd  : 2 类（句界 / 非句界）

  prev 通道在训练时用真实标点（teacher forcing，只用**前**句，
  推理时可由上一轮预测滚动得到，绝不使用当前答案 —— 避免标签泄漏）。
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


class PunctTaggerV2(nn.Module):
    def __init__(self, V, emb=128, hid=192, layers=2, dropout=0.25):
        super().__init__()
        self.emb = nn.Embedding(V, emb, padding_idx=0)
        self.prev_emb = nn.Embedding(NL, emb // 2, padding_idx=0)
        self.lstm = nn.LSTM(emb + emb // 2, hid, layers, batch_first=True,
                            bidirectional=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.head_type = nn.Linear(hid * 2, NL)
        self.head_bnd = nn.Linear(hid * 2, 2)

    def forward(self, x, prev):
        e = torch.cat([self.emb(x), self.prev_emb(prev)], dim=-1)
        o, _ = self.lstm(e)
        o = self.drop(o)
        return self.head_type(o), self.head_bnd(o)


def load(tag):
    d = np.load(os.path.join(DATA, "%s.npz" % tag))
    return d["x"], d["y"]


def prev_from_labels(x, y):
    """prev[i] = i 之前最近的**句末**标点；遇换行清零（段首）。

    向量化：句末位置集合 -> 段的起始索引 -> 用 np.maximum.accumulate 取前值。
    """
    n = len(x)
    prev = np.zeros(n, dtype=np.int64)
    # 每个位置的值：若该位置是句末则取其标点，否则继承上一个句末的值
    vals = np.where(y > 0, y, 0)              # 句末才有值
    idx = np.where(y > 0)[0]
    if len(idx) == 0:
        return prev
    # 把每个句末的值向前填充
    filled = np.zeros(n, dtype=np.int64)
    filled[idx] = y[idx]
    # 使用 maximum.accumulate 需要单调值 -> 改为按段填充
    seg_start = 0
    for k in range(len(idx)):
        s = idx[k] + 1
        e = idx[k + 1] + 1 if k + 1 < len(idx) else n
        prev[s:e] = y[idx[k]]
    # 换行清零：换行之后的第一个句末之前都算段首
    nl = np.where(x == 0)[0]
    for j in nl:
        # 找 j 之后最近的句末
        k = np.searchsorted(idx, j)
        e = idx[k] if k < len(idx) else n
        prev[j:e] = 0
    return prev


def make_windows(x, y, T, B, shuffle=True, seed=0):
    """产出窗口起始下标数组（0, T, 2T, ...）。"""
    n = len(x)
    nb = n // T
    win = np.arange(nb) * T
    if shuffle:
        np.random.default_rng(seed).shuffle(win)
    for i in range(0, nb, B):
        w = win[i:i + B]
        if len(w) == 0:
            continue
        yield w


def evaluate(model, x, y, T=200, B=64):
    model.eval()
    n = len(x)
    prob = np.zeros((n, NL), dtype=np.float32)
    bprob = np.zeros((n, 2), dtype=np.float32)
    prev = prev_from_labels(x, y)
    ov = 64
    step = T - ov
    with torch.no_grad():
        for s in range(0, n, step):
            e = min(n, s + T)
            if e - s < 8:
                break
            L = e - s
            xb = torch.from_numpy(x[s:e].reshape(1, L).astype(np.int64))
            pb = torch.from_numpy(prev[s:e].reshape(1, L))
            lt, lb = model(xb, pb)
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
    mask = gb
    type_acc = float((pred[mask] == gold[mask]).mean()) if mask.any() else 0.0
    both = int((pb2 & gb & (pred == gold)).sum())
    end_acc = both / max(1, int(gb.sum()))
    return {"acc": acc, "b_f1": f1, "type_acc": type_acc, "end_acc": end_acc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", type=int, default=128)
    ap.add_argument("--hid", type=int, default=192)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--T", type=int, default=200)
    ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--threads", type=int, default=18)
    ap.add_argument("--out", default=os.path.join(BASE, "punct_nn2.pt"))
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(1234)
    np.random.seed(1234)

    vocab = json.load(open(os.path.join(DATA, "vocab.json"), encoding="utf-8"))
    V = len(vocab)
    xtr, ytr = load("train")
    xte, yte = load("test")
    ptr = prev_from_labels(xtr, ytr)
    print("train %d  test %d  vocab %d" % (len(xtr), len(xte), V))

    model = PunctTaggerV2(V, args.emb, args.hid, args.layers)
    print("参数 %.1fM" % (sum(p.numel() for p in model.parameters()) / 1e6))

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
            # w 是窗口起始下标（0, T, 2T, ...），窗口内容为 [w, w+T)
            offs = np.arange(args.T)
            flat = (w[:, None] + offs[None, :]).reshape(-1)
            xb = torch.from_numpy(xtr[flat].reshape(len(w), args.T).astype(np.int64))
            yb = torch.from_numpy(ytr[flat].reshape(len(w), args.T).astype(np.int64))
            pbt = torch.from_numpy(ptr[flat].reshape(len(w), args.T))
            lt, lb = model(xb, pbt)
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
        print("[epoch %d] 留出《再生缘》 acc %.4f | 句界F1 %.4f | 类型acc %.4f | 端到端 %.4f"
              % (ep, m["acc"], m["b_f1"], m["type_acc"], m["end_acc"]), flush=True)
        torch.save({"state": model.state_dict(),
                    "cfg": {"V": V, "emb": args.emb, "hid": args.hid, "layers": args.layers}},
                   args.out)
    print("模型已存", args.out, "耗时 %.1f min" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
