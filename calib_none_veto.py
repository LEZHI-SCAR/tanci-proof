# -*- coding: utf-8 -*-
"""几何句界否决阈值（NONE_VETO）的标定。

问题
----
《筆生花》成品的均句长是 **9.50 字/句**，而人工精校本只有 **6.34 字/句**。
排查结论：几何切分本身没问题——

    版面墨迹间隙 ≥ 20px 判为句界，一竖列约 6.3 字
    与人工精校本的 6.34 字/句高度吻合

真正的元凶是 `bert_infer.predict_units` 的否决阈值：

    p(NONE) >= none_veto  ->  合并相邻几何单元

当前 none_veto = 0.55。模型在「此处无标点」上极其确信
（实测 pmax 中位 0.89），于是大量**本该断开的几何句界被否决**，
句子被合并，均句长从 6.3 涨到 9.5。

做法
----
用**人工精校句子本身**当候选几何界（理想几何界，句界 F1 = 1），
再套上「否决」逻辑，扫描不同 none_veto 下的最终结果，
找出与人工最接近的阈值。

产出
----
    work/none_veto_sweep.json

用法
----
    python calib_none_veto.py --model models/punct_bert_p8.pt
"""
import os
import re
import sys
import json
import argparse
import difflib

import numpy as np
import torch

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

RE_HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
LABELS = ["NONE", "，", "。", "？", "！"]


def load_gold():
    raw = open(os.path.join(BASE, "work", "docx", "笔生花_精校本_第七回.txt"),
               encoding="utf-8", errors="ignore").read()
    raw = raw.replace("\r", "\n")
    raw = re.sub(r"[ \t　]+", "", raw)
    chars, labels, sents, buf = [], [], [], []
    for c in raw:
        if RE_HAN.match(c):
            chars.append(c); labels.append(0); buf.append(c)
        elif c == "\n":
            if buf:
                sents.append("".join(buf)); buf = []
            chars.append("\n"); labels.append(0)
        elif c in LABELS[1:]:
            if buf:
                labels[-1] = LABELS.index(c)
                sents.append("".join(buf)); buf = []
        else:
            if buf:
                buf.append(c)
    if buf:
        sents.append("".join(buf))
    return chars, np.array(labels, dtype=np.int64), sents


def model_predict(model, tokenizer, chars, max_len=256, stride=224):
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
            ids, _l, hp = encode_batch(tokenizer, chunk, [0] * len(chunk), max_len)
            ids_t = torch.tensor([ids], dtype=torch.long)
            attn_t = torch.ones(1, len(ids), dtype=torch.long)
            lt, _lb = model(ids_t, attn_t)
            pt = F.softmax(lt[0], dim=-1).numpy()
            for ci, h in enumerate(hp):
                if s + ci >= n:
                    break
                probs[s + ci] = pt[h]
            if e >= n:
                break
            s += stride
    return probs


def apply_veto(chars, probs, gold_sents, none_veto, bias=None):
    """模拟 predict_units：以人工句子为候选界，按 none_veto 否决。

    返回 (合并后的句子列表, 句界F1, 类型acc, 句一致率, 均句长)
    """
    import prior_calib
    tp = probs if bias is None else prior_calib.apply_bias(probs, bias)

    # 候选界 = 人工句子的末字位置
    bounds = []
    idx = 0
    for s in gold_sents:
        idx += len(s)
        if idx < len(chars):
            bounds.append(idx - 1)

    out = []
    buf = []
    for i, c in enumerate(chars):
        if not RE_HAN.match(c):
            continue
        buf.append(c)
        if i in bounds:
            p_none = float(tp[i, 0])
            if p_none >= none_veto:
                continue          # 否决：与下一单元合并
            out.append("".join(buf))
            buf = []
    if buf:
        out.append("".join(buf))

    # 与人工比对
    gold_y = None
    return out


def sent_match_rate(gold_sents, pred_sents):
    sm = difflib.SequenceMatcher(None, gold_sents, pred_sents, autojunk=False)
    matched = 0
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            if gold_sents[a + k] == pred_sents[b + k]:
                matched += 1
    return matched, max(1, len(gold_sents))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(BASE, "models", "punct_bert_p8.pt"))
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", default=os.path.join(BASE, "work", "none_veto_sweep.json"))
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    import train_punct_bert as T
    import prior_calib
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(T.BERT_DIR)
    chars, gold_y, gold_sents = load_gold()
    print("金标准: %d 字 / %d 句 / 均句长 %.2f"
          % (len(chars), len(gold_sents), len(chars) / max(1, len(gold_sents))))

    ck = torch.load(args.model, map_location="cpu", weights_only=False)
    model = T.BertPunct(T.BERT_DIR)
    model.load_state_dict(ck["state"])
    model.eval()
    probs = model_predict(model, tokenizer, chars)

    # 候选界位置
    bounds = []
    idx = 0
    for s in gold_sents:
        idx += len(s)
        if idx < len(chars):
            bounds.append(idx - 1)
    bound_set = set(bounds)

    bias = prior_calib.make_bias()
    rows = []
    for use_bias in (False, True):
        tp = probs if not use_bias else prior_calib.apply_bias(probs, bias)
        for nv in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
                   0.55, 0.6, 0.7, 0.8, 0.9, 0.95]:
            out = []
            buf = []
            for i, c in enumerate(chars):
                if not RE_HAN.match(c):
                    continue
                buf.append(c)
                if i in bound_set:
                    if float(tp[i, 0]) >= nv:
                        continue
                    out.append("".join(buf))
                    buf = []
            if buf:
                out.append("".join(buf))
            matched, tot = sent_match_rate(gold_sents, out)
            avg = len(chars) / max(1, len(out))
            rows.append({"bias": use_bias, "none_veto": nv,
                         "sent_match": round(matched / tot, 4),
                         "n_sents": len(out), "avg_len": round(avg, 2)})
            print("   bias=%-5s none_veto=%.2f  句一致 %.4f  句数 %4d  均句长 %.2f"
                  % (use_bias, nv, matched / tot, len(out), avg))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    best = max(rows, key=lambda r: r["sent_match"])
    print("\n最佳: bias=%s none_veto=%.2f 句一致 %.4f 均句长 %.2f"
          % (best["bias"], best["none_veto"], best["sent_match"], best["avg_len"]))
    print("已写 %s" % args.out)


if __name__ == "__main__":
    main()
