# -*- coding: utf-8 -*-
"""
标点模型评测器 v2 —— 走 BERT subword 编码（与训练/推理完全一致）。

评测集：
  Tier A  work/evalA_jj.npz    晋江版人工精校标点（简体，弹词正文）
  Tier B  work/evalB_98.npz    1998 版印刷标点（简体，含 OCR 噪声）
  Tier C  work/evalC_zg.npz    誊印全本（繁体影印 OCR，标签来自跨源迁移）

指标：
  句界F1 / 句界P / 句界R   二分类：是否句末标点
  类型acc                  在 gold 为句末标点的位置，类型是否正确
  句一致率                 句界集合交并比
  均句长                   断句粒度（模型 vs 金标）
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
    """与 pseudo_label.infer_probs 同构。返回 probs[N,5]、valid[N]。"""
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
    type_acc = float((p[sel] == g[sel]).mean()) if sel.any() else 0.0
    ps = set(np.where(pb == 1)[0].tolist())
    gs = set(np.where(gb == 1)[0].tolist())
    sent_iou = len(ps & gs) / max(1, len(ps | gs))

    def avg_len(mask_b):
        idx = np.where(mask_b == 1)[0]
        if len(idx) == 0:
            return 0.0
        return float(np.diff(np.concatenate([[-1], idx])).mean())

    return {"句界F1": f1, "句界P": prec, "句界R": rec,
            "类型acc": type_acc, "句界IoU": sent_iou,
            "模型均句长": avg_len(pb), "金标均句长": avg_len(gb),
            "模型句数": int(pb.sum()), "金标句数": int(gb.sum())}


def load_set(path):
    """兼容两种评测集格式：
       A) chars + y  （跨源迁移/互证格式）
       B) test_x/test_y + vocab.json （本机构建格式）
    """
    z = np.load(path, allow_pickle=True)
    if "chars" in z:
        chars = [c if isinstance(c, str) else str(c) for c in z["chars"].tolist()]
        y = z["y"]
        return chars, y
    vocab = json.load(open(path + ".vocab.json", encoding="utf-8"))
    inv = {i: c for c, i in vocab.items()}
    x = z["test_x"]
    y = z["test_y"]
    chars = [inv.get(int(i), "\n") for i in x]
    return chars, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--evals", default="work/evalA_jj.npz,work/evalB_98.npz")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-chars", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    sys.path.insert(0, BASE)
    import train_punct_bert as T
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(T.BERT_DIR)

    evals = [p for p in args.evals.split(",") if p.strip() and os.path.exists(p)]
    for p in args.evals.split(","):
        if p.strip() and not os.path.exists(p):
            print("跳过不存在的评测集 %s" % p)

    hdr = ("%-20s %-10s %8s %8s %8s %9s %9s %9s %9s"
           % ("模型", "评测集", "句界F1", "句界P", "句界R", "类型acc",
              "句界IoU", "模型均句", "金标均句"))
    print(hdr)
    print("-" * len(hdr))

    for mname in [m.strip() for m in args.models.split(",") if m.strip()]:
        mp = os.path.join(BASE, "models", mname)
        if not os.path.exists(mp):
            print("模型不存在: %s" % mp)
            continue
        ck = torch.load(mp, map_location="cpu", weights_only=False)
        model = T.BertPunct(T.BERT_DIR)
        model.load_state_dict(ck["state"])
        model.eval()

        for ep in evals:
            chars, gold = load_set(ep)
            if args.max_chars and len(chars) > args.max_chars:
                chars = chars[:args.max_chars]
                gold = gold[:args.max_chars]
            probs, valid = infer_probs(model, tok, chars)
            pred = probs.argmax(axis=1).astype(np.int64)
            mask = (gold >= 0) & valid
            r = score(pred, gold, mask)
            tag = os.path.basename(ep).replace(".npz", "")
            if r is None:
                print("%-20s %-10s 无有效标签" % (mname, tag))
                continue
            print("%-20s %-10s %8.4f %8.4f %8.4f %9.4f %9.4f %9.2f %9.2f"
                  % (mname, tag, r["句界F1"], r["句界P"], r["句界R"],
                     r["类型acc"], r["句界IoU"], r["模型均句长"], r["金标均句长"]))
            if args.tag:
                # tag 可能含 / 等非法文件名字符，需净化
                safe = "".join(c if c.isalnum() or c in "-_" else "_"
                               for c in args.tag)
                with open(os.path.join(BASE, "work", "eval_%s_%s.json"
                                       % (safe, tag)), "w",
                          encoding="utf-8") as f:
                    json.dump(r, f, ensure_ascii=False, indent=1)
        del model


if __name__ == "__main__":
    main()
