# -*- coding: utf-8 -*-
"""用预训练中文 RoBERTa 做标点恢复微调（token classification）。

为什么换架构
------------
此前用字符级 BiLSTM 从零训练（326 万 token），本质是「让模型从语料里
重新学一遍语言」，缺少预训练的世界知识与语义理解能力。
预训练 RoBERTa 已经内化了汉语的语法、语义、搭配知识，
微调时只需要学「在什么位置该断句、断什么标点」这一层任务知识。

这与经典 LM 的解释同源：
    「通过旁边语句表达的意思推理出此处隐含的标点」
—— 标点在这里扮演的角色，正相当于 masked LM 里被遮住的 token：
    都是「此处有一个信息缺失，需要靠上下文补全」。

与 masked LM 的区别（重要）：
    * masked LM  遮住**字**，预测字
    * 本任务     标点**从不进入输入**，预测标点
    所以推理时输入形态与训练完全一致（无标点纯字符流），
    不存在「测试时找不到一句」的问题。

数据
----
pdata/train.npz: x=token id 流（纯字符，0=换行）, y=标点标签
                标签 0=NONE 1=， 2=。 3=？ 4=！
推理时需要把字符流编码成 RoBERTa subword 序列，
并把标签对齐到 subword（只保留首 subword 承载标签）。

标签对齐：BERT 的 WordPiece 对中文基本按字切（实测「少霞正在讀文章」
切成 7 个字），但对罕见繁体字可能切多片。规则：
    一个汉字的所有 subword 中，只有**第一个**承载该字的标签，
    其余置为 -100（不参与 loss）。
"""
import os
import config_paths as _cfg
import os, sys, json, time, argparse, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = _cfg.BASE
sys.path.insert(0, BASE)
from train_punct_nn3 import load, make_windows
import train_punct_nn3

LABELS = ["NONE", "，", "。", "？", "！"]
NL = len(LABELS)
BERT_DIR = os.path.join(BASE, "models", "bert")


class BertPunct(nn.Module):
    def __init__(self, bert_dir, n_labels=NL, dropout=0.1):
        super().__init__()
        from transformers import AutoModel
        self.bert = AutoModel.from_pretrained(bert_dir, use_safetensors=False)
        h = self.bert.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.head_type = nn.Linear(h, n_labels)
        self.head_bnd = nn.Linear(h, 2)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kw = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kw["token_type_ids"] = token_type_ids
        o = self.bert(**kw).last_hidden_state
        o = self.drop(o)
        return self.head_type(o), self.head_bnd(o)


def encode_batch(tokenizer, chars, labels, max_len):
    """把字符序列编码成 subword，标签对齐到首 subword。

    返回 input_ids / labels(-100 忽略) / head_pos（每个字符的首 subword 下标）
    """
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    unk_id = tokenizer.unk_token_id

    input_ids = [cls_id]
    lab = [-100]
    head_pos = []          # 每个字符的首 subword 在 input_ids 中的下标
    truncated = False
    for i, ch in enumerate(chars):
        if len(input_ids) >= max_len - 1:
            truncated = True
            break
        y = int(labels[i]) if i < len(labels) else -100
        if y < 0 or y >= NL:
            y = -100
        if ch == "\n":
            input_ids.append(unk_id)
            lab.append(y)
            head_pos.append(len(input_ids) - 1)
            continue
        t = tokenizer.tokenize(ch)
        if not t:
            continue
        ids = tokenizer.convert_tokens_to_ids(t)
        head_pos.append(len(input_ids))          # 该字符的首 subword 位置
        for j, tid in enumerate(ids):
            if len(input_ids) >= max_len - 1:
                truncated = True
                break
            input_ids.append(int(tid))
            lab.append(y if j == 0 else -100)
        if truncated:
            break
    input_ids.append(sep_id)
    lab.append(-100)
    input_ids = input_ids[:max_len]
    lab = lab[:max_len]
    return input_ids, lab, head_pos


class CharEncoder:
    """把 id 序列还原成字符，供 tokenize 使用。"""

    def __init__(self, vocab):
        self.inv = {}
        for ch, i in vocab.items():
            self.inv.setdefault(i, ch)

    def chars(self, ids):
        return [self.inv.get(int(i), "") for i in ids]


def evaluate(model, tokenizer, enc, x, y, max_len=256, B=8, limit=None,
             bnd_thresh=0.5):
    """留出集评测。

    双头评测（2026-10-29 起）
    ----------------------
    旧版只用**类型头** argmax 判定句界，因类型头 NONE 类被降权（0.25）
    而系统性偏向标点 -> 过度断句，且指标失真。

    现在按生产链路的口径评测：
      * 句界位置  = 边界头 p(bnd=1) >= bnd_thresh
      * 标点类型  = 类型头在 4 类标点中的 argmax
    同时保留类型头 argmax 作为对照，便于观察两个头的行为差异。
    """
    model.eval()
    n = len(x) if limit is None else min(len(x), limit)
    stride = max_len - 32
    probs = np.zeros((n, NL), dtype=np.float32)
    bprobs = np.zeros((n, 2), dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    with torch.no_grad():
        for s in range(0, n, stride):
            e = min(n, s + max_len)
            if e - s < 8:
                break
            chunk = enc.chars(x[s:e])
            lab_chunk = y[s:e]
            ids, labs, head_pos = encode_batch(tokenizer, chunk, lab_chunk, max_len)
            ids_t = torch.tensor([ids], dtype=torch.long)
            attn_t = torch.ones(1, len(ids), dtype=torch.long)
            lt, lb = model(ids_t, attn_t)
            pt = F.softmax(lt[0], dim=-1).numpy()
            pb = F.softmax(lb[0], dim=-1).numpy()
            for ci, hp in enumerate(head_pos):
                if s + ci >= n:
                    break
                probs[s + ci] = pt[hp]
                bprobs[s + ci] = pb[hp]
                valid[s + ci] = True
    y_eval = y[:n]
    m = valid & (y_eval >= 0)
    gold = y_eval
    gb = (gold > 0) & m

    # ---- 类型头 argmax（旧口径，仅作对照）----
    pred = probs.argmax(axis=1)
    acc = float((pred[m] == gold[m]).mean())
    pb2 = (pred > 0) & m
    tp = int((pb2 & gb).sum()); fp = int((pb2 & ~gb).sum()); fn = int((~pb2 & gb).sum())
    pr = tp / max(1, tp + fp); rc = tp / max(1, tp + fn)
    f1 = 2 * pr * rc / max(1e-9, pr + rc)
    type_acc = float((pred[gb] == gold[gb]).mean()) if gb.any() else 0.0

    # ---- 双头（新口径，与生产链路一致）----
    isb = (bprobs[:, 1] >= bnd_thresh) & m
    dpred = np.zeros(n, dtype=np.int64)
    if isb.any():
        dpred[isb] = probs[isb, 1:].argmax(axis=1) + 1
    db = (dpred > 0) & m
    d_tp = int((db & gb).sum()); d_fp = int((db & ~gb).sum()); d_fn = int((~db & gb).sum())
    d_pr = d_tp / max(1, d_tp + d_fp); d_rc = d_tp / max(1, d_tp + d_fn)
    d_f1 = 2 * d_pr * d_rc / max(1e-9, d_pr + d_rc)
    d_type = float((dpred[gb] == gold[gb]).mean()) if gb.any() else 0.0
    d_e2e = (int((db & gb & (dpred == gold)).sum())
             / max(1, int(gb.sum())))

    def avg_len(mask_b):
        idx = np.where(mask_b == 1)[0]
        if len(idx) == 0:
            return 0.0
        return float(np.diff(np.concatenate([[-1], idx])).mean())

    return {"acc": acc, "b_f1": f1, "type_acc": type_acc, "end_acc": type_acc,
            "d_f1": d_f1, "d_type": d_type, "d_e2e": d_e2e,
            "d_len": avg_len(db), "g_len": avg_len(gb)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--B", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--train_chars", type=int, default=400000)
    ap.add_argument("--eval_chars", type=int, default=60000)
    ap.add_argument("--out", default=os.path.join(BASE, "models", "punct_bert.pt"))
    ap.add_argument("--freeze", type=int, default=4, help="冻结底部 N 层（含 embedding）")
    ap.add_argument("--resume", default=None, help="从该检查点续训")
    ap.add_argument("--data", default="pdata", help="训练数据目录（pdata / pdata2 ...）")
    ap.add_argument("--w-none", type=float, default=0.70,
                    help="类型头 NONE 类的类别权重（1.0 = 不加权）。"
                         "旧版 0.25 会造成「偏向预测标点」的过度断句")
    ap.add_argument("--w-bnd", type=float, default=1.0,
                    help="边界头 loss 权重（旧版 0.5）。"
                         "边界头是断句位置的主任务，应与类型头同权")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(1234)
    np.random.seed(1234)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(BERT_DIR)
    data_dir = os.path.join(BASE, args.data)
    if not os.path.isdir(data_dir):
        raise SystemExit("数据目录不存在: %s" % data_dir)
    # train_punct_nn3.load() 内部使用模块级 DATA，这里一并切换
    train_punct_nn3.DATA = data_dir
    vocab = json.load(open(os.path.join(data_dir, "vocab.json"), encoding="utf-8"))
    enc = CharEncoder(vocab)

    xtr, ytr = load("train")
    xte, yte = load("test")
    print("train %d  test %d" % (len(xtr), len(xte)))

    model = BertPunct(BERT_DIR)
    print("参数 %.1fM" % (sum(p.numel() for p in model.parameters()) / 1e6))

    # 分层学习率 + 冻结底层（CPU 上提速，效果损失很小）
    if args.freeze:
        for p in model.bert.embeddings.parameters():
            p.requires_grad = False
        for i in range(args.freeze):
            for p in model.bert.encoder.layer[i].parameters():
                p.requires_grad = False
        print("已冻结 embedding + 底部 %d 层" % args.freeze)
    decay, no_decay, low = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "encoder.layer." in n:
            li = int(n.split("encoder.layer.")[1].split(".")[0])
            if li < args.freeze:
                continue
            (low if li < 6 else decay).append(p)
        elif any(k in n for k in ("bias", "LayerNorm.weight")):
            no_decay.append(p)
        else:
            decay.append(p)
    opt = torch.optim.AdamW([
        {"params": decay, "lr": args.lr},
        {"params": no_decay, "lr": args.lr},
        {"params": low, "lr": args.lr * 0.3},
    ], weight_decay=0.01)
    base_lrs = [g["lr"] for g in opt.param_groups]
    # 类别权重：NONE（0）降权，其余等权。
    #
    # 为什么要降权
    # ------------
    # 句界位置只占约 14%（其余 86% 是 NONE），
    # 不加权时模型会**塌缩到全 NONE**（早期 pdata4/pdata5 的 F1=0 就是这个原因）。
    #
    # 但降权幅度不能太大
    # ------------------
    # 旧版用 wt[0] = 0.25，即把 NONE 的惩罚压到 1/4：
    #   模型在「本该 NONE 却预测成标点」时只受 1/4 的惩罚
    #   => 系统性偏向预测标点 => **过度断句**
    # 实测（p9）：类型头 argmax 在 evalB_98 上精确率仅 0.670 / 召回 0.981，
    #   模型均句 5.00 而金标 7.32；推理侧 none_veto 阈值 >=0.20 完全不触发
    #   （p(NONE) 已被压得极低，无法靠阈值压制）。
    #
    # 现在的做法
    # ----------
    # 1) 类型头的 NONE 权重温和下调（默认 0.70），不再造成单向偏置；
    # 2) **断句位置由边界头决定**（二分类、原本无权重，训练目标未被扭曲），
    #    类型头只负责「断成什么标点」—— 见 infer_dual_head；
    # 3) 边界头 loss 权重提高到 1.0（原来 0.5），使它成为真正的主任务。
    wt = torch.ones(NL)
    wt[0] = args.w_none
    lossf_t = nn.CrossEntropyLoss(weight=wt, ignore_index=-100)
    lossf_b = nn.CrossEntropyLoss(ignore_index=-100)

    # 训练样本数（字符级）
    n_chars = args.train_chars
    n_win = n_chars // args.max_len
    steps_per_epoch = n_win // args.B
    total = args.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(1, total),
                                                pct_start=0.1)
    print("每 epoch %d 步，共 %d 步" % (steps_per_epoch, total))

    step = 0
    t0 = time.time()
    ckpt_path = args.out + ".ckpt"
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state"])
        step = ck.get("step", 0)
        print("从 %s 续训（step=%d）" % (args.resume, step), flush=True)
    for ep in range(args.epochs):
        model.train()
        run = 0.0; cnt = 0
        # 随机取窗口
        rng = np.random.default_rng(ep)
        starts = rng.integers(0, len(xtr) - args.max_len - 2, size=n_win)
        for i in range(0, n_win, args.B):
            batch = starts[i:i + args.B]
            ii, ll = [], []
            for s in batch:
                chunk = enc.chars(xtr[s:s + args.max_len])
                lab_chunk = ytr[s:s + args.max_len]
                a, c, _hp = encode_batch(tokenizer, chunk, lab_chunk, args.max_len)
                ii.append(a); ll.append(c)
            # 对齐长度
            L = max(len(z) for z in ii)
            ids_t = torch.zeros(len(ii), L, dtype=torch.long)
            attn_t = torch.zeros(len(ii), L, dtype=torch.long)
            lab_t = torch.full((len(ii), L), -100, dtype=torch.long)
            for r in range(len(ii)):
                ids_t[r, :len(ii[r])] = torch.tensor(ii[r])
                attn_t[r, :len(ll[r])] = 1
                lab_t[r, :len(ll[r])] = torch.tensor(ll[r])
            lt, lb = model(ids_t, attn_t)
            # 类型头用原始标签（0-4）；边界头用二值化标签（0/1）
            #
            # **边界头必须与类型头同步 ignore**（2026-10-29 修正）：
            # 伪标签数据里低置信位置写为 -100（不参与 loss）。若边界头不
            # 同步忽略，这些位置会被当成「负类」教给边界头——即教模型
            # 「这里没有句界」，反而把正确的伪标签信号抹掉。
            # 同时 padding 位置也不再参与边界 loss。
            bnd_t = torch.where(lab_t < 0,
                                torch.full_like(lab_t, -100),
                                (lab_t > 0).long())
            loss = (lossf_t(lt.reshape(-1, NL), lab_t.reshape(-1))
                    + args.w_bnd * lossf_b(lb.reshape(-1, 2), bnd_t.reshape(-1)))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step < total - 1:
                # OneCycleLR 需按绝对 step 推进，续训时手动设置
                sched.step()
            run += float(loss.detach()); cnt += 1; step += 1
            if cnt % 50 == 0:
                el = time.time() - t0
                print("  ep%d %4d/%d loss %.4f %.0fs (%.2fs/step)"
                      % (ep, cnt, steps_per_epoch, run / cnt, el, el / cnt), flush=True)
            if cnt % 500 == 0:
                # 先存 checkpoint，再评估 —— 避免评估出错导致进度丢失
                torch.save({"state": model.state_dict(), "step": step,
                            "cfg": {"n_labels": NL, "data": args.data}}, ckpt_path)
                m = evaluate(model, tokenizer, enc, xte, yte, args.max_len, args.B,
                             limit=min(args.eval_chars, 8000))
                print("    [中途] 类型头 acc %.4f | 句界F1 %.4f | 类型 %.4f "
                      "|| 双头 F1 %.4f | 类型 %.4f | 端到端 %.4f | 均句 %.2f/%.2f"
                      % (m["acc"], m["b_f1"], m["type_acc"],
                         m["d_f1"], m["d_type"], m["d_e2e"], m["d_len"], m["g_len"]),
                      flush=True)
                model.train()
        m = evaluate(model, tokenizer, enc, xte, yte, args.max_len, args.B,
                     limit=args.eval_chars)
        print("[epoch %d] 留出《再生缘》 类型头 acc %.4f | 句界F1 %.4f | 类型 %.4f "
              "|| 双头 F1 %.4f | 类型 %.4f | 端到端 %.4f | 均句 %.2f/%.2f"
              % (ep, m["acc"], m["b_f1"], m["type_acc"],
                 m["d_f1"], m["d_type"], m["d_e2e"], m["d_len"], m["g_len"]),
              flush=True)
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        torch.save({"state": model.state_dict(),
                    "cfg": {"n_labels": NL, "data": args.data}}, args.out)
    print("模型已存", args.out, "耗时 %.1f min" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
