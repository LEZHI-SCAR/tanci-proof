# -*- coding: utf-8 -*-
"""金标准验收：《筆生花》人工精校本第七回上的逐句对照评测。

为什么要有这个
--------------
交叉评测（cross_eval_bert.py）给的是「模型 vs 自己的测试集」，能证明
模型学会了**某种规律**，但证明不了它学会了**这本书的规律**。

真正的验收标准只有一个：**模型标出来的句子，和人工精校的句子一致多少**。
人工精校本第七回是唯一一份逐字人工校对的**目标书**原文，
因此它既是金标准，也是唯一的同分布评测集。

四项指标
--------
1. 句界 F1 —— 「该断的地方断对了没有」
2. 类型准确率 —— 「断对的地方，标点类型对不对」
3. **逐句一致率** —— 按句序列对齐，人工句子与模型句子完全相同的比例
   （用 difflib 做序列对齐，允许一处增删，其余配对）
4. **均句长** —— 最直观的稀疏度指标：
   人工 6.32 字/句 vs 现成品 9.50 字/句，模型的均句长应向人工靠拢

用法
----
    python eval_gold.py --models punct_bert_p3.pt,punct_bert_p5.pt,punct_bert_p8.pt
"""
import os
import re
import sys
import json
import argparse
import difflib
import collections

import numpy as np
import torch

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

GOLD_TXT = os.path.join(BASE, "work", "docx", "笔生花_精校本_第七回.txt")
RE_HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
RE_PUNCT = re.compile(r"[，。！？、；：]")
LABELS = ["NONE", "，", "。", "？", "！"]


def load_gold():
    """读精校本 -> (字符流, 人工标签序列, 人工句子列表)。"""
    raw = open(GOLD_TXT, encoding="utf-8", errors="ignore").read()
    raw = raw.replace("\r", "\n")
    raw = re.sub(r"[ \t　]+", "", raw)
    chars = []
    labels = []
    sents = []
    buf = []
    for c in raw:
        if RE_HAN.match(c):
            chars.append(c)
            labels.append(0)
            buf.append(c)
        elif c == "\n":
            if buf:
                sents.append("".join(buf))
                buf = []
            chars.append("\n")
            labels.append(0)
        elif RE_PUNCT.match(c):
            if buf:
                if c in LABELS:
                    labels[-1] = LABELS.index(c)
                    sents.append("".join(buf))
                    buf = []
                else:
                    # 「、；：」不在模型的 4 类标点体系内。
                    # 既不给标签、也不切句——当作句内字符保留，
                    # 否则人工切句与模型切句的口径不一致，
                    # 会同时污染句界 F1（虚增误报）与句一致率。
                    buf.append(c)
        elif c in "、；：":
            if buf:
                buf.append(c)
    if buf:
        sents.append("".join(buf))
    return chars, labels, sents


def model_predict(model, tokenizer, chars, max_len=256, stride=224):
    """返回每字标点概率 (N,5)。"""
    import torch.nn.functional as F
    from train_punct_bert import encode_batch
    n = len(chars)
    probs = np.zeros((n, 5), dtype=np.float32)
    s = 0
    with torch.no_grad():
        while s < n:
            e = min(n, s + max_len - 2)
            chunk = chars[s:e]
            if len(chunk) < 4:
                break
            ids, _l, head_pos = encode_batch(tokenizer, chunk, [0] * len(chunk), max_len)
            ids_t = torch.tensor([ids], dtype=torch.long)
            attn_t = torch.ones(1, len(ids), dtype=torch.long)
            lt, _lb = model(ids_t, attn_t)
            pt = F.softmax(lt[0], dim=-1).numpy()
            for ci, hp in enumerate(head_pos):
                if s + ci >= n:
                    break
                probs[s + ci] = pt[hp]
            if e >= n:
                break
            s += stride
    return probs


def split_by_pred(chars, pred):
    """按预测的标点位置切句。"""
    sents = []
    buf = []
    for c, p in zip(chars, pred):
        if c == "\n":
            if buf:
                sents.append("".join(buf))
                buf = []
            continue
        if not RE_HAN.match(c):
            continue
        buf.append(c)
        if p > 0:
            sents.append("".join(buf))
            buf = []
    if buf:
        sents.append("".join(buf))
    return sents


def sent_match_rate(gold_sents, pred_sents):
    """序列对齐后，完全相同的句子比例。

    用 difflib.SequenceMatcher 的匹配块：匹配上的块中，
    两侧句子文本完全相同才算「一句对上」。
    """
    sm = difflib.SequenceMatcher(None, gold_sents, pred_sents, autojunk=False)
    matched = 0
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            if gold_sents[a + k] == pred_sents[b + k]:
                matched += 1
    return matched, max(1, len(gold_sents))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="punct_bert_p3.pt,punct_bert_p5.pt")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--no-prior", action="store_true", help="不做先验校准")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    import train_punct_bert as T
    import prior_calib
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(T.BERT_DIR)

    chars, gold_y, gold_sents = load_gold()
    gold_y = np.array(gold_y, dtype=np.int64)
    n_gold_punct = int((gold_y > 0).sum())
    print("金标准《筆生花》人工精校第七回")
    print("  字符 %d，句子 %d，标点 %d，均句长 %.2f"
          % (len(chars), len(gold_sents), n_gold_punct, len(chars) / max(1, len(gold_sents))))
    print()

    bias = None if args.no_prior else prior_calib.make_bias()

    print("%-22s %8s %8s %8s %8s %8s" %
          ("模型", "句界F1", "类型acc", "句一致", "均句长", "标点数"))
    print("-" * 70)
    print("%-22s %8s %8s %8s %8.2f %8d" %
          ("(人工精校)", "-", "-", "-", len(chars) / max(1, len(gold_sents)), n_gold_punct))

    for m in args.models.split(","):
        mp = os.path.join(BASE, "models", m)
        if not os.path.exists(mp):
            print("%-22s  (缺失)" % m)
            continue
        ck = torch.load(mp, map_location="cpu", weights_only=False)
        model = T.BertPunct(T.BERT_DIR)
        model.load_state_dict(ck["state"])
        model.eval()

        probs = model_predict(model, tokenizer, chars)
        if bias is not None:
            probs = prior_calib.apply_bias(probs, bias)
        pred = probs.argmax(axis=1)

        # 句界 F1（用类型头 argmax 是否为标点作为边界判据）
        gm = gold_y > 0
        pm = pred > 0
        tp = int((gm & pm).sum()); fp = int((~gm & pm).sum()); fn = int((gm & ~pm).sum())
        pr = tp / max(1, tp + fp); rc = tp / max(1, tp + fn)
        f1 = 2 * pr * rc / max(1e-9, pr + rc)
        # 类型准确率（只在对上的句界上算）
        both = gm & pm
        type_acc = float((pred[both] == gold_y[both]).mean()) if both.any() else 0.0

        psents = split_by_pred(chars, pred)
        matched, tot = sent_match_rate(gold_sents, psents)
        avg_len = len(chars) / max(1, len(psents))
        print("%-22s %8.4f %8.4f %8.4f %8.2f %8d"
              % (m, f1, type_acc, matched / tot, avg_len, int(pm.sum())))


if __name__ == "__main__":
    main()
