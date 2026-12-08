# -*- coding: utf-8 -*-
"""步骤 E-3：候选判定头（候选级标点模型）的训练。

════════════════════════════════════════════════════════════════════
范式
════════════════════════════════════════════════════════════════════
p10（自由预测）：逐 token 预测标点位置 ⇒ 过度断句。
p9 时代的病根：类型头 NONE 权重被压到 0.25 ⇒ 系统性偏向标点。
p10 改成双头（边界头定位置 + 类型头定类型）后 F1 提升，
但「该在哪断」仍然是模型**从零猜**。

本脚本（步骤 E）：**先验先行，模型只做判别**
  1. 候选生成器（七字格律）先给出候选位置集合 C
     —— 实测召回 99.82%（晋江版留出集），密度 1.46；
  2. 模型只在 C 上判别「这里是不是边界 / 什么标点」。

⇒ 断句位置的**候选集**由格律决定（可解释、可复算），
   模型只解决「候选里哪些是真边界」这一层语义判断。

════════════════════════════════════════════════════════════════════
模型
════════════════════════════════════════════════════════════════════
class CandPunct
    bert (RoBERTa, 与 p10 同架构)
    head_type : 5 类  NONE / ， / 。 / ？ / ！
    head_bnd  : 2 类  是否边界
    cand_emb  : Embedding(2, h)   ← **新增的候选通道**
        o = bert_out + cand_emb(cand)

cand_emb 把「此位置是否为格律候选」直接注入 hidden state，
模型因此能**看见先验**，而不只是「被限制在候选上算 loss」。

⚠️ 但模型**不依赖**这个通道也能工作（--mode cand 时通道只是辅助），
    所以评测里会额外报告「关掉候选通道」时的表现，
    以分离「候选通道的贡献」与「loss mask 的贡献」。

════════════════════════════════════════════════════════════════════
两种训练模式（必须同超参，才能把差异归因到「格律先验」）
════════════════════════════════════════════════════════════════════
  --mode free : 无候选通道，全位置算 loss
                 ⇒ 「同数据、同样超参的自由预测」对照
  --mode cand : 有候选通道，**只在候选位**算 loss
                 ⇒ 「格律先验 + 判定头」

两者只在 (候选通道, loss mask) 上不同 ⇒ 差值即格律先验的净效应。

⚠️ **不要把候选位当作评测口径的作弊**
    free 模式的评测也要报「在候选位上评」的口径，
    否则两者不可比。eval_cand_punct.py 会同时输出两套数字。

数据
----
  work/lhm_cand_p10/{train.npz,test.npz}
      x(int32 字符 id) / y(int64 标点标签) / c(uint8 候选位)
  标签与 x 均为**源文推导**（见 build_e3_cand_data.py v2），
  已通过 diag_e3_label_check.py 的逐位源文级校验（0 失配）。

环境
----
  torch 在 C:/Users/27968/.workbuddy/binaries/python/envs/default/Scripts/python.exe
  （D:/Python/Python314/python.exe 无 torch）
"""
import config_paths as _cfg
import os
import sys
import json
import time
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = _cfg.BASE
sys.path.insert(0, BASE)

LABELS = ["NONE", "，", "。", "？", "！"]
NL = len(LABELS)
BERT_DIR = os.path.join(BASE, "models", "bert")


# ----------------------------------------------------------------------
# 模型
# ----------------------------------------------------------------------
class CandPunct(nn.Module):
    """候选判定头模型。

    use_cand=True  → 注入候选通道（cand_emb）。
    use_cand=False → 与 p10 的 BertPunct 完全同构（用于迁移与对照）。
    """

    def __init__(self, bert_dir, n_labels=NL, dropout=0.1, use_cand=True):
        super().__init__()
        from transformers import AutoModel
        self.bert = AutoModel.from_pretrained(bert_dir, use_safetensors=False)
        h = self.bert.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.head_type = nn.Linear(h, n_labels)
        self.head_bnd = nn.Linear(h, 2)
        self.use_cand = use_cand
        if use_cand:
            self.cand_emb = nn.Embedding(2, h)

    def forward(self, input_ids, attention_mask, cand_ids=None):
        kw = {"input_ids": input_ids, "attention_mask": attention_mask}
        o = self.bert(**kw).last_hidden_state
        if self.use_cand:
            if cand_ids is None:
                cand_ids = torch.zeros_like(input_ids)
            o = o + self.cand_emb(cand_ids)
        o = self.drop(o)
        return self.head_type(o), self.head_bnd(o)


def load_init(model, ckpt_path):
    """从 p10 检查点迁移初始化（缺少 cand_emb ⇒ strict=False）。"""
    if not ckpt_path or not os.path.exists(ckpt_path):
        return None
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    st = ck["state"]
    own = model.state_dict()
    skip = [k for k in own if k not in st]
    missing = [k for k in st if k not in own]
    model.load_state_dict(st, strict=False)
    print("迁移初始化 %s：载入 %d 个张量，跳过 %s，源有但模型无 %s"
          % (os.path.basename(ckpt_path), len(st) - len(missing), skip, missing))
    return ck


# ----------------------------------------------------------------------
# 编码
# ----------------------------------------------------------------------
def encode_batch(tokenizer, chars, labels, cands, max_len):
    """字符序列 → subword，标签与候选标志都对齐到**首 subword**。

    返回 (input_ids, labels[-100 忽略], cand_ids, head_pos)
      cand_ids：首 subword 承载该字符的候选标志；其余 subword 置 0
    """
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    unk_id = tokenizer.unk_token_id

    input_ids = [cls_id]
    lab = [-100]
    cid = [0]
    head_pos = []
    truncated = False
    for i, ch in enumerate(chars):
        if len(input_ids) >= max_len - 1:
            truncated = True
            break
        y = int(labels[i]) if i < len(labels) else -100
        if y < 0 or y >= NL:
            y = -100
        c = int(cands[i]) if i < len(cands) else 0
        if ch == "\n":
            input_ids.append(unk_id)
            lab.append(y)
            cid.append(0)          # 换行不是候选
            head_pos.append(len(input_ids) - 1)
            continue
        t = tokenizer.tokenize(ch)
        if not t:
            continue
        ids = tokenizer.convert_tokens_to_ids(t)
        head_pos.append(len(input_ids))
        for j, tid in enumerate(ids):
            if len(input_ids) >= max_len - 1:
                truncated = True
                break
            input_ids.append(int(tid))
            lab.append(y if j == 0 else -100)
            cid.append(c if j == 0 else 0)
        if truncated:
            break
    input_ids.append(sep_id)
    lab.append(-100)
    cid.append(0)
    input_ids = input_ids[:max_len]
    lab = lab[:max_len]
    cid = cid[:max_len]
    return input_ids, lab, cid, head_pos


class CharEncoder:
    """把 id 序列还原成字符，供 tokenize 使用。"""

    def __init__(self, vocab):
        self.inv = {}
        for ch, i in vocab.items():
            self.inv.setdefault(i, ch)

    def chars(self, ids):
        return [self.inv.get(int(i), "") for i in ids]


# ----------------------------------------------------------------------
# 数据
# ----------------------------------------------------------------------
def load_cand(tag, data_dir):
    d = np.load(os.path.join(data_dir, "%s.npz" % tag))
    return d["x"], d["y"], d["c"]


# ----------------------------------------------------------------------
# 训练
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cand", "free"], default="cand")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--B", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--threads", type=int, default=9)
    ap.add_argument("--train_chars", type=int, default=1000000)
    ap.add_argument("--eval_chars", type=int, default=200000)
    ap.add_argument("--freeze", type=int, default=4)
    ap.add_argument("--w-none", type=float, default=0.70)
    ap.add_argument("--w-bnd", type=float, default=1.0)
    ap.add_argument("--data", default=os.path.join(BASE, "work", "lhm_cand_p10"))
    ap.add_argument("--init", default=os.path.join(BASE, "models", "punct_bert_p10.pt"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(1234)
    np.random.seed(1234)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(BERT_DIR)
    vocab = json.load(open(os.path.join(args.data, "vocab.json"), encoding="utf-8"))
    enc = CharEncoder(vocab)

    xtr, ytr, ctr = load_cand("train", args.data)
    xte, yte, cte = load_cand("test", args.data)
    print("[%s] train %d  test %d  候选位 train %d (%.2f%%)"
          % (args.mode, len(xtr), len(xte), int(ctr.sum()),
             100.0 * ctr.sum() / len(xtr)))

    use_cand = (args.mode == "cand")
    model = CandPunct(BERT_DIR, use_cand=use_cand)
    load_init(model, args.init)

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
    steps_per_epoch = (args.train_chars // args.max_len) // args.B
    total = args.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr,
                                                total_steps=max(1, total),
                                                pct_start=0.1)
    print("每 epoch %d 步，共 %d 步" % (steps_per_epoch, total))

    wt = torch.ones(NL)
    wt[0] = args.w_none
    lossf_t = nn.CrossEntropyLoss(weight=wt, ignore_index=-100)
    lossf_b = nn.CrossEntropyLoss(ignore_index=-100)

    out = args.out or os.path.join(BASE, "models",
                                    "punct_cand_p1.pt" if use_cand else "punct_free_lhm.pt")
    ckpt_path = out + ".ckpt"

    import eval_cand_punct as EV

    step = 0
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        run = 0.0
        cnt = 0
        rng = np.random.default_rng(ep)
        starts = rng.integers(0, max(1, len(xtr) - args.max_len - 2),
                              size=steps_per_epoch * args.B)
        for i in range(0, steps_per_epoch * args.B, args.B):
            batch = starts[i:i + args.B]
            ii, ll, cc = [], [], []
            for s in batch:
                chunk = enc.chars(xtr[s:s + args.max_len])
                lab_chunk = ytr[s:s + args.max_len]
                cand_chunk = ctr[s:s + args.max_len]
                a, c, d, _hp = encode_batch(tokenizer, chunk, lab_chunk,
                                            cand_chunk, args.max_len)
                ii.append(a)
                ll.append(c)
                cc.append(d)
            L = max(len(z) for z in ii)
            ids_t = torch.zeros(len(ii), L, dtype=torch.long)
            attn_t = torch.zeros(len(ii), L, dtype=torch.long)
            lab_t = torch.full((len(ii), L), -100, dtype=torch.long)
            can_t = torch.zeros(len(ii), L, dtype=torch.long)
            for r in range(len(ii)):
                ids_t[r, :len(ii[r])] = torch.tensor(ii[r])
                attn_t[r, :len(ll[r])] = 1
                lab_t[r, :len(ll[r])] = torch.tensor(ll[r])
                can_t[r, :len(cc[r])] = torch.tensor(cc[r])
            lt, lb = model(ids_t, attn_t, can_t)

            # ---- 候选位 mask：只在 c==1 处算 loss（cand 模式）----
            if use_cand:
                lab_t = torch.where(can_t == 1, lab_t,
                                    torch.full_like(lab_t, -100))
            bnd_t = torch.where(lab_t < 0,
                                torch.full_like(lab_t, -100),
                                (lab_t > 0).long())
            loss = (lossf_t(lt.reshape(-1, NL), lab_t.reshape(-1))
                    + args.w_bnd * lossf_b(lb.reshape(-1, 2), bnd_t.reshape(-1)))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step < total - 1:
                sched.step()
            run += float(loss.detach())
            cnt += 1
            step += 1
            if cnt % 50 == 0:
                el = time.time() - t0
                print("  ep%d %4d/%d loss %.4f %.0fs (%.2fs/step)"
                      % (ep, cnt, steps_per_epoch, run / cnt, el, el / cnt), flush=True)
            if cnt % 300 == 0:
                torch.save({"state": model.state_dict(), "step": step,
                            "cfg": {"n_labels": NL, "mode": args.mode}}, ckpt_path)
                model.eval()   # ★ 评测前切 eval 模式（否则 dropout 污染）
                m = EV.evaluate(model, tokenizer, enc, xte, yte, cte,
                                args.max_len, args.B,
                                limit=min(args.eval_chars, 60000),
                                cand_restrict=use_cand)
                print("    [中途] 自由位 F1 %.4f | 候选位 F1 %.4f | 端到端 %.4f "
                      "| 均句 %.2f | 7字句 %.2f%% | 碎句 %.2f%%"
                      % (m["free_f1"], m["cand_f1"], m["cand_e2e"],
                         m["cand_len"], 100 * m["cand_p7"], 100 * m["cand_frag"]),
                      flush=True)
                model.train()
        # ★ 评测前必须 model.eval()：CandPunct.forward 里有 nn.Dropout(0.1)，
        #   训练态下评测 ⇒ 数字带随机噪声（重跑会变、且与离线评测对不上）。
        model.eval()
        m = EV.evaluate(model, tokenizer, enc, xte, yte, cte, args.max_len,
                        args.B, limit=args.eval_chars, cand_restrict=use_cand)
        print("[epoch %d] 自由位 F1 %.4f (P %.4f R %.4f) | 候选位 F1 %.4f "
              "(P %.4f R %.4f) | 端到端 %.4f | 均句 %.2f | 7字句 %.2f%% "
              "| 碎句 %.2f%%"
              % (ep, m["free_f1"], m["free_p"], m["free_r"],
                 m["cand_f1"], m["cand_p"], m["cand_r"], m["cand_e2e"],
                 m["cand_len"], 100 * m["cand_p7"], 100 * m["cand_frag"]),
              flush=True)
        torch.save({"state": model.state_dict(),
                    "cfg": {"n_labels": NL, "mode": args.mode}}, out)
    print("模型已存", out, "耗时 %.1f min" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
