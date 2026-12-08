# -*- coding: utf-8 -*-
"""把评测集的双头概率缓存到磁盘，供规则搜索离线反复分析。

为什么
----
每次规则搜索都要重跑一遍 BERT 前向（5 个评测集 × 6 万字 ≈ 10 分钟）。
但规则搜索本身是**纯后处理**（argmax / 阈值 / 先验平移），
与模型前向无关 —— 把 probs 缓存下来后，搜索变成秒级，
可以放开扫几千组参数组合。

产物：work/probs_cache/<model>__<eval>.npz
      含 type_probs[N,5] / bnd_probs[N,2] / gold[N] / valid[N]
"""
import config_paths as _cfg
import os
import sys
import json
import argparse

import numpy as np
import torch

BASE = _cfg.BASE
CACHE = os.path.join(BASE, "work", "probs_cache")


def infer_dual(model, tokenizer, chars, max_len=256, stride=224, batch=24):
    from bert_fast import CharTokenizer
    tk = CharTokenizer(tokenizer)
    n = len(chars)
    tp = np.zeros((n, 5), dtype=np.float32)
    bp = np.zeros((n, 2), dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    wins, s = [], 0
    while s < n:
        e = min(n, s + max_len)
        if e - s < 4:
            break
        wins.append((s, e))
        if e >= n:
            break
        s += stride
    with torch.no_grad():
        for b0 in range(0, len(wins), batch):
            chunk = wins[b0:b0 + batch]
            enc = []
            for (a, b) in chunk:
                ids, head_pos = tk.encode(chars[a:b], max_len)
                enc.append((a, b, ids, head_pos))
            L = max(len(z[2]) for z in enc)
            ids_t = torch.zeros(len(enc), L, dtype=torch.long)
            attn_t = torch.zeros(len(enc), L, dtype=torch.long)
            for r, (_a, _b, ids, _hp) in enumerate(enc):
                ids_t[r, :len(ids)] = torch.tensor(ids, dtype=torch.long)
                attn_t[r, :len(ids)] = 1
            lt, lb = model(ids_t, attn_t)
            pt = torch.softmax(lt, dim=-1).numpy()
            pb = torch.softmax(lb, dim=-1).numpy()
            for r, (a, b, _ids, head_pos) in enumerate(enc):
                for ci, hp in enumerate(head_pos):
                    gi = a + ci
                    if gi >= n:
                        break
                    tp[gi] = pt[r, hp]
                    bp[gi] = pb[r, hp]
                    valid[gi] = True
    return tp, bp, valid


def load_set(path):
    z = np.load(path, allow_pickle=True)
    if "chars" in z:
        chars = [c if isinstance(c, str) else str(c) for c in z["chars"].tolist()]
        return chars, z["y"]
    vocab = json.load(open(path + ".vocab.json", encoding="utf-8"))
    inv = {i: c for c, i in vocab.items()}
    x, y = z["test_x"], z["test_y"]
    return [inv.get(int(i), "\n") for i in x], y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="punct_bert_p8.pt,punct_bert_p9.pt")
    ap.add_argument("--evals", default="work/evalA_jj.npz,work/evalB_98.npz,"
                                      "work/evalD_consistent.npz,"
                                      "work/evalE_gold.npz,work/evalF_trad.npz")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-chars", type=int, default=0, help="0=不限")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    sys.path.insert(0, BASE)
    import train_punct_bert as T
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(T.BERT_DIR)
    os.makedirs(CACHE, exist_ok=True)

    evals = [p for p in args.evals.split(",") if p.strip() and os.path.exists(p)]
    for mname in [m.strip() for m in args.models.split(",") if m.strip()]:
        mp = os.path.join(BASE, "models", mname)
        if not os.path.exists(mp):
            print("跳过", mname)
            continue
        ck = torch.load(mp, map_location="cpu", weights_only=False)
        model = T.BertPunct(T.BERT_DIR)
        model.load_state_dict(ck["state"])
        model.eval()
        for ep in evals:
            tag = os.path.basename(ep).replace(".npz", "")
            out = os.path.join(CACHE, "%s__%s.npz" % (mname[:-3], tag))
            if os.path.exists(out):
                print("已缓存，跳过:", os.path.basename(out))
                continue
            chars, gold = load_set(ep)
            if args.max_chars and len(chars) > args.max_chars:
                chars, gold = chars[:args.max_chars], gold[:args.max_chars]
            tp, bp, valid = infer_dual(model, tok, chars)
            np.savez_compressed(out, tp=tp, bp=bp, gold=gold, valid=valid)
            print("缓存 %-28s %7d 字  -> %s"
                  % (tag, len(chars), os.path.basename(out)), flush=True)
        del model
    print("\n缓存目录: %s" % CACHE)


if __name__ == "__main__":
    main()
