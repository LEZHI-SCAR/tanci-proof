# -*- coding: utf-8 -*-
"""
标点决策阈值标定。

问题：基线模型在三层评测集上都是「精确率 0.50~0.56 / 召回率 0.72~0.75」，
     即**标点标多了**（均句长 5.4 vs 金标 7.2~8.0）。

机制：模型对每个字输出 5 类概率（NONE / ， / 。 / ？ / ！）。
     推理时若 p(NONE) 过高则丢弃该位置（build_book4 里的 none_veto）。
     阈值若偏低，标点就多。

本脚本在评测集上扫描阈值 / 先验，找到最优决策规则。
"""
import os
import re
import sys
import json
import glob
import argparse
import collections

import numpy as np
import torch
import torch.nn.functional as F

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
LABELS = ["NONE", "，", "。", "？", "！"]


def infer_probs(model, tokenizer, chars, max_len=256):
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    unk_id = tokenizer.unk_token_id
    n = len(chars)
    probs = np.zeros((n, 5), dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    s = 0
    while s < n:
        e = min(n, s + max_len - 2)
        chunk = chars[s:e]
        if len(chunk) < 4:
            break
        input_ids = [cls_id]
        head_pos = []
        for ch in chunk:
            if len(input_ids) >= max_len - 1:
                break
            if ch == "\n":
                input_ids.append(unk_id)
                head_pos.append(len(input_ids) - 1)
                continue
            t = tokenizer.tokenize(ch)
            if not t:
                continue
            ids = tokenizer.convert_tokens_to_ids(t)
            head_pos.append(len(input_ids))
            input_ids.extend(int(v) for v in ids)
        input_ids.append(sep_id)
        ids_t = torch.tensor([input_ids], dtype=torch.long)
        attn_t = torch.ones(1, len(input_ids), dtype=torch.long)
        with torch.no_grad():
            lt, _ = model(ids_t, attn_t)
        pt = F.softmax(lt[0], dim=-1).numpy()
        for ci, hp in enumerate(head_pos):
            gi = s + ci
            if gi >= n:
                break
            probs[gi] = pt[hp]
            valid[gi] = True
        s = e
    return probs, valid


def load_set(path):
    z = np.load(path, allow_pickle=True)
    if "chars" in z:
        chars = [c if isinstance(c, str) else str(c) for c in z["chars"].tolist()]
        return chars, z["y"]
    vocab = json.load(open(path + ".vocab.json", encoding="utf-8"))
    inv = {i: c for c, i in vocab.items()}
    x = z["test_x"]
    chars = [inv.get(int(i), "\n") for i in x]
    return chars, z["test_y"]


def apply_rule(probs, none_veto, prior=None, prior_w=0.0):
    """决策：先按 prior 调整概率，再 argmax，再 none_veto 过滤。

    prior 是 4 类标点的相对权重（不含 NONE），prior_w 是其对数权重。
    """
    p = probs.copy()
    if prior is not None and prior_w > 0:
        logp = np.log(np.clip(p, 1e-9, 1.0))
        lp = np.log(np.clip(np.asarray(prior, dtype=np.float64), 1e-6, 1.0))
        logp[:, 1:] += prior_w * lp[None, :]
        logp -= logp.max(axis=1, keepdims=True)
        p = np.exp(logp)
        p /= p.sum(axis=1, keepdims=True)
    pred = p.argmax(axis=1).astype(np.int64)
    if none_veto > 0:
        pred[p[:, 0] >= none_veto] = 0
    return pred


def metrics(pred, gold, mask):
    m = mask
    p = pred[m]
    g = gold[m]
    if len(g) == 0:
        return None
    pb = (p > 0).astype(np.int32)
    gb = (g > 0).astype(np.int32)
    tp = int(((pb == 1) & (gb == 1)).sum())
    fp = int(((pb == 1) & (gb == 0)).sum())
    fn = int(((pb == 0) & (gb == 1)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    sel = gb == 1
    tacc = float((p[sel] == g[sel]).mean()) if sel.any() else 0.0
    ps = set(np.where(pb == 1)[0].tolist())
    gs = set(np.where(gb == 1)[0].tolist())
    iou = len(ps & gs) / max(1, len(ps | gs))

    def avg_len(mb):
        idx = np.where(mb == 1)[0]
        return float(np.diff(np.concatenate([[-1], idx])).mean()) if len(idx) else 0.0

    return {"F1": f1, "P": prec, "R": rec, "type": tacc, "IoU": iou,
            "model_len": avg_len(pb), "gold_len": avg_len(gb),
            "npred": int(pb.sum()), "ngold": int(gb.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="punct_bert_p5.pt")
    ap.add_argument("--evals", default="work/evalA_jj.npz,work/evalB_98.npz,"
                                      "work/evalD_consistent.npz")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--max-chars", type=int, default=50000)
    ap.add_argument("--out", default="work/threshold_calib.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    sys.path.insert(0, BASE)
    import train_punct_bert as T
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(T.BERT_DIR)

    mp = os.path.join(BASE, "models", args.model)
    ck = torch.load(mp, map_location="cpu", weights_only=False)
    model = T.BertPunct(T.BERT_DIR)
    model.load_state_dict(ck["state"])
    model.eval()

    evals = [p for p in args.evals.split(",") if p.strip() and os.path.exists(p)]

    # 缓存概率，避免重复推理
    cache = []
    for ep in evals:
        chars, gold = load_set(ep)
        if args.max_chars and len(chars) > args.max_chars:
            chars = chars[:args.max_chars]
            gold = gold[:args.max_chars]
        probs, valid = infer_probs(model, tok, chars)
        cache.append((os.path.basename(ep)[:12], probs, gold, valid))
        print("缓存 %s: %d 字" % (os.path.basename(ep)[:12], len(chars)))

    # 扫描 none_veto
    print("\n=== none_veto 扫描（无先验调整）===")
    hdr = "%-12s %8s %8s %8s %9s %9s %9s %9s" % (
        "评测集", "veto", "F1", "P", "R", "type", "模型均句", "金标均句")
    print(hdr)
    best = {}
    for veto in [0.0, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75,
                 0.8, 0.85, 0.9]:
        for (name, probs, gold, valid) in cache:
            pred = apply_rule(probs, veto)
            m = (gold >= 0) & valid
            r = metrics(pred, gold, m)
            if r is None:
                continue
            print("%-12s %8.2f %8.4f %8.4f %8.4f %9.4f %9.2f %9.2f"
                  % (name, veto, r["F1"], r["P"], r["R"], r["type"],
                     r["model_len"], r["gold_len"]))
            key = name
            if key not in best or r["F1"] > best[key][1]:
                best[key] = (veto, r["F1"], r)
    print("\n=== 各集最优 none_veto ===")
    for k, (v, f1, r) in best.items():
        print("  %-14s veto=%.2f  F1=%.4f  P=%.4f R=%.4f type=%.4f  均句 %.2f/%.2f"
              % (k, v, f1, r["P"], r["R"], r["type"], r["model_len"], r["gold_len"]))

    # 先验扫描（在最优 veto 附近）
    print("\n=== 先验权重扫描（逗号加权）===")
    print("%-12s %8s %8s %8s %8s %9s %9s" % (
        "评测集", "veto", "prior_w", "F1", "P", "R", "type"))
    for (name, probs, gold, valid) in cache:
        veto = best[name][0]
        for pw in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
            # 先验：略微抬高逗号比例（训练集逗号占比低于金标）
            # prior 是 **4 类标点** 的相对权重（不含 NONE）
            prior = np.array([1.6, 1.0, 1.0, 1.0], dtype=np.float64)
            prior /= prior.sum()
            pred = apply_rule(probs, veto, prior, pw)
            m = (gold >= 0) & valid
            r = metrics(pred, gold, m)
            print("%-12s %8.2f %8.2f %8.4f %8.4f %9.4f %9.4f"
                  % (name, veto, pw, r["F1"], r["P"], r["R"], r["type"]))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({k: {"veto": v[0], "F1": v[1], **{kk: float(vv) for kk, vv in v[2].items()}}
                   for k, v in best.items()}, f, ensure_ascii=False, indent=1)
    print("\n-> %s" % args.out)


if __name__ == "__main__":
    main()
