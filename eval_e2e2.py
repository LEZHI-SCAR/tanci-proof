# -*- coding: utf-8 -*-
"""
端到端评测 v2：模型从**无标点文字流**恢复标点（多评测集版）。

真实推理场景的忠实模拟：
    输入 = 剥掉所有标点的纯文字流（影印本 OCR 的形态）
    输出 = 模型断的句 + 标点类型
    金标 = 人工标点版

与 eval_punct_sets 的差别：
    eval_punct_sets = 逐字分类评测（模型本就输出每字标点概率）
    本脚本 = 成品级评测：加先验校准 + 否决规则后，拼出可读成品文本

用法：
    python eval_e2e2.py --model punct_bert_p8.pt --sets work/evalA_jj.npz
"""
import os
import re
import sys
import json
import argparse
import collections

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
LABELS = ["NONE", "，", "。", "？", "！"]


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


def build_text(chars, pred):
    out = []
    for i, c in enumerate(chars):
        out.append(c)
        if i < len(pred) and pred[i] > 0:
            out.append(LABELS[pred[i]])
    return "".join(out)


def score(pred, gold, mask):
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
    ap.add_argument("--model", default="punct_bert_p8.pt")
    ap.add_argument("--sets", default="work/evalA_jj.npz,work/evalB_98.npz,"
                                      "work/evalD_consistent.npz")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--max-chars", type=int, default=30000)
    ap.add_argument("--none-veto", type=float, default=0.20)
    ap.add_argument("--no-prior", action="store_true")
    ap.add_argument("--dump", default="")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(args.threads)
    sys.path.insert(0, BASE)
    import train_punct_bert as T
    import pseudo_label as PL
    import prior_calib
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(T.BERT_DIR)

    mp = os.path.join(BASE, "models", args.model)
    ck = torch.load(mp, map_location="cpu", weights_only=False)
    model = T.BertPunct(T.BERT_DIR)
    model.load_state_dict(ck["state"])
    model.eval()

    bias = prior_calib.make_bias()
    prior_calib.report(bias)

    print("\n%-22s %-12s %8s %8s %8s %9s %9s %9s %9s"
          % ("模型", "评测集", "句界F1", "句界P", "句界R", "类型acc",
             "句界IoU", "模型均句", "金标均句"))
    print("-" * 108)
    for sp in args.sets.split(","):
        if not sp.strip() or not os.path.exists(sp):
            continue
        chars, gold = load_set(sp)
        if args.max_chars and len(chars) > args.max_chars:
            chars = chars[:args.max_chars]
            gold = gold[:args.max_chars]
        probs, valid = PL.infer_probs(model, tok, chars)
        if not args.no_prior:
            probs = prior_calib.apply_bias(probs, bias)
        pred = probs.argmax(axis=1).astype(np.int64)
        if args.none_veto > 0:
            pred[probs[:, 0] >= args.none_veto] = 0
        mask = (gold >= 0) & valid
        r = score(pred, gold, mask)
        if r is None:
            continue
        print("%-22s %-12s %8.4f %8.4f %8.4f %9.4f %9.4f %9.2f %9.2f"
              % (args.model, os.path.basename(sp)[:12], r["F1"], r["P"], r["R"],
                 r["type"], r["IoU"], r["model_len"], r["gold_len"]))
        if args.dump:
            os.makedirs(os.path.dirname(args.dump), exist_ok=True)
            with open("%s_%s.txt" % (args.dump, os.path.basename(sp)[:12]),
                      "w", encoding="utf-8") as f:
                f.write(build_text(chars, pred))


if __name__ == "__main__":
    main()
