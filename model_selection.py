# -*- coding: utf-8 -*-
"""
模型选型报告：把多个模型 × 多个评测集的结果汇总成一张表。

这是「以榴花梦三版对照为准」这一决策的落地：
用大规模评测集选模型，而不是用 5.5 千字的精校本。

输出：
  work/model_selection.json
  docs/模型选型报告.md（可选 --md）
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

EVAL_ORDER = [
    ("work/evalF_zaiyiyuan.npz", "F 再生缘精校"),
    ("work/evalA_jj.npz", "A 榴花梦晋江"),
    ("work/evalB_98.npz", "B 榴花梦1998"),
    ("work/evalD_consistent.npz", "D 双版本互证"),
    ("work/evalE_gold.npz", "E 筆生花精校"),
]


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
    return [inv.get(int(i), "\n") for i in x], z["test_y"]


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
            "npred": int(pb.sum()), "ngold": int(gb.sum()),
            "n": int(len(g))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="punct_bert_p3.pt,punct_bert_p5.pt,"
                                       "punct_bert_p8.pt")
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--max-chars", type=int, default=60000)
    ap.add_argument("--none-veto", type=float, default=0.20)
    ap.add_argument("--out", default="work/model_selection.json")
    ap.add_argument("--md", default="")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    sys.path.insert(0, BASE)
    import train_punct_bert as T
    import prior_calib
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(T.BERT_DIR)

    bias = prior_calib.make_bias()
    sets = [(p, n) for p, n in EVAL_ORDER if os.path.exists(p)]

    results = collections.OrderedDict()
    for mname in [m.strip() for m in args.models.split(",") if m.strip()]:
        mp = os.path.join(BASE, "models", mname)
        if not os.path.exists(mp):
            print("跳过（不存在）: %s" % mname)
            continue
        ck = torch.load(mp, map_location="cpu", weights_only=False)
        model = T.BertPunct(T.BERT_DIR)
        model.load_state_dict(ck["state"])
        model.eval()
        row = {}
        for path, name in sets:
            chars, gold = load_set(path)
            if args.max_chars and len(chars) > args.max_chars:
                chars = chars[:args.max_chars]
                gold = gold[:args.max_chars]
            probs, valid = infer_probs(model, tok, chars)
            probs = prior_calib.apply_bias(probs, bias)
            pred = probs.argmax(axis=1).astype(np.int64)
            if args.none_veto > 0:
                pred[probs[:, 0] >= args.none_veto] = 0
            r = score(pred, gold, (gold >= 0) & valid)
            if r:
                row[name] = r
        results[mname] = row
        del model

    # 输出表
    hdr = "%-22s" % "模型"
    for _, n in sets:
        hdr += " | %-16s" % n
    print(hdr)
    print("-" * len(hdr))
    for m, row in results.items():
        line = "%-22s" % m
        for _, n in sets:
            r = row.get(n)
            line += " | F1=%.4f t=%.3f" % (r["F1"], r["type"]) if r else " | -"
        print(line)

    print()
    print("%-22s %10s %10s %10s" % ("模型", "大集均值F1", "小集均值F1", "加权F1"))
    big = ["F 再生缘精校", "A 榴花梦晋江", "B 榴花梦1998", "D 双版本互证"]
    small = ["E 筆生花精校"]
    for m, row in results.items():
        bs = [row[n]["F1"] for n in big if n in row]
        ss = [row[n]["F1"] for n in small if n in row]
        tot_w = sum(row[n]["n"] for n in sets[0][1] if n in row) if False else 0
        wsum = wnum = 0.0
        for n, r in row.items():
            wsum += r["F1"] * r["n"]
            wnum += r["n"]
        print("%-22s %10.4f %10.4f %10.4f"
              % (m, np.mean(bs) if bs else 0, np.mean(ss) if ss else 0,
                 wsum / max(1, wnum)))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("\n-> %s" % args.out)

    if args.md:
        lines = ["# 模型选型报告", "",
                 "> 生成时间：自动生成　｜　评测器：`eval_punct_sets.py`", "",
                 "## 评测集", "",
                 "| 代号 | 内容 | 规模 |", "|---|---|---|"]
        for path, n in sets:
            z = np.load(path, allow_pickle=True)
            if "chars" in z:
                nc = len(z["chars"])
                npu = int((z["y"] > 0).sum())
            else:
                nc = len(z["test_x"])
                npu = int((z["test_y"] > 0).sum())
            lines.append("| %s | `%s` | %s 字 / %s 标点 |"
                         % (n, os.path.basename(path), nc, npu))
        lines += ["", "## 结果", "",
                  "| 模型 | " + " | ".join(n for _, n in sets) + " |",
                  "|" + "---|" * (len(sets) + 1)]
        for m, row in results.items():
            cells = []
            for _, n in sets:
                r = row.get(n)
                cells.append("F1 %.4f / 类型 %.3f" % (r["F1"], r["type"])
                             if r else "-")
            lines.append("| %s | %s |" % (m, " | ".join(cells)))
        with open(args.md, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print("-> %s" % args.md)


if __name__ == "__main__":
    main()
