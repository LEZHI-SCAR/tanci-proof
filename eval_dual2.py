# -*- coding: utf-8 -*-
"""评测集加载与双头评测（统一入口）。

支持的评测集格式
----------------
A) `chars` + `y`                     跨源迁移 / 互证 / evalG_chen
B) `test_x` / `test_y` + .vocab.json   build_eval_lhm 建的（留出段在 test）
C) `train_x` / `train_y` + .npz.vocab.json  build_eval_holdout 建的
   （留出卷全部内容在 train_x）

加载规则
--------
按 **test 段优先、train 段兜底** 取文本：
评测集的本意就是「不参与训练的那部分」，所以 test_x 优先；
若 test_x 为空（C 格式），取 train_x。

双头评测
--------
与生产链路一致：
  句界位置 = 边界头 p(bnd=1) >= thresh
  标点类型 = 类型头在 4 类标点中的 argmax
同时输出「类型头 argmax」的旧口径作为对照。
"""
import os
import re
import sys
import json
import argparse
import collections

import numpy as np
import torch

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
LABELS = ["NONE", "，", "。", "？", "！"]


def find_vocab(p):
    cands = [p + ".vocab.json",
             p.replace(".npz", ".vocab.json"),
             os.path.join(os.path.dirname(p),
                          os.path.basename(p).replace(".npz", ".vocab.json"))]
    d = os.path.dirname(p)
    if os.path.basename(d):
        cands.append(os.path.join(d, "vocab.json"))
    for c in cands:
        if os.path.exists(c):
            return c
    return None


def load_set(path):
    """-> (chars:list[str], y:np.ndarray)"""
    z = np.load(path, allow_pickle=True)
    if "chars" in z.files:
        chars = [c if isinstance(c, str) else str(c)
                 for c in z["chars"].tolist()]
        return chars, z["y"]
    vp = find_vocab(path)
    if not vp:
        raise FileNotFoundError("找不到词表: %s" % path)
    v = json.load(open(vp, encoding="utf-8"))
    inv = {i: c for c, i in v.items()}
    for xk, yk in (("test_x", "test_y"), ("train_x", "train_y")):
        if xk in z.files and len(z[xk]):
            return [inv.get(int(i), "\n") for i in z[xk]], z[yk]
    raise ValueError("评测集为空: %s" % path)


def infer_dual(model, tokenizer, chars, max_len=256, stride=224, batch=24,
               tk=None):
    from bert_fast import CharTokenizer
    if tk is None:
        tk = CharTokenizer(tokenizer)
    n = len(chars)
    tp = np.zeros((n, 5), dtype=np.float32)
    bp = np.zeros((n, 2), dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    if n == 0:
        return tp, bp, valid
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


def score(pred, gold, mask):
    m = mask
    p, g = pred[m], gold[m]
    if len(g) == 0:
        return None
    pb, gb = (p > 0).astype(np.int32), (g > 0).astype(np.int32)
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
    e2e = int(((pb == 1) & (gb == 1) & (p == g)).sum()) / max(1, int(gb.sum()))

    def avg_len(mb):
        idx = np.where(mb == 1)[0]
        if len(idx) == 0:
            return 0.0
        return float(np.diff(np.concatenate([[-1], idx])).mean())
    return {"F1": f1, "P": prec, "R": rec, "type": tacc, "IoU": iou,
            "e2e": e2e, "model_len": avg_len(pb), "gold_len": avg_len(gb),
            "npred": int(pb.sum()), "ngold": int(gb.sum())}


def decide_dual(tp, bp, thresh):
    from punct_decide import decide
    return decide(tp, bp, bnd_thresh=thresh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="punct_bert_p9.pt")
    ap.add_argument("--evals", default="work/evalA2_jjhold.npz,"
                                      "work/evalB2_98hold.npz,"
                                      "work/evalG_chen_simp.npz,"
                                      "work/evalG_chen_trad.npz,"
                                      "work/evalE_gold.npz")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-chars", type=int, default=0)
    ap.add_argument("--thresh", default="0.30,0.40,0.50,0.60,0.70,0.80,0.90")
    ap.add_argument("--out", default="work/eval_dual_report.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    sys.path.insert(0, BASE)
    import train_punct_bert as T
    from transformers import AutoTokenizer
    from bert_fast import CharTokenizer
    tok = AutoTokenizer.from_pretrained(T.BERT_DIR)
    tk = CharTokenizer(tok)

    ths = [float(x) for x in args.thresh.split(",")]
    evals = [p for p in args.evals.split(",")
             if p.strip() and os.path.exists(p.strip())]
    report = {}

    for mname in [m.strip() for m in args.models.split(",") if m.strip()]:
        mp = os.path.join(BASE, "models", mname)
        if not os.path.exists(mp):
            print("模型不存在:", mp)
            continue
        ck = torch.load(mp, map_location="cpu", weights_only=False)
        model = T.BertPunct(T.BERT_DIR)
        model.load_state_dict(ck["state"])
        model.eval()
        print("\n" + "=" * 76)
        print("模型 %s" % mname)
        print("=" * 76)
        for ep in evals:
            chars, gold = load_set(ep)
            if args.max_chars and len(chars) > args.max_chars:
                chars, gold = chars[:args.max_chars], gold[:args.max_chars]
            tp, bp, valid = infer_dual(model, tok, chars, tk=tk)
            mask = (gold >= 0) & valid
            tag = os.path.basename(ep).replace(".npz", "")
            print("\n--- %s (%d 字) ---" % (tag, len(chars)))
            r0 = score(tp.argmax(axis=1).astype(np.int64), gold, mask)
            if r0:
                print("  旧口径 类型头 argmax : F1 %.4f  P %.4f  R %.4f  "
                      "type %.4f  均句 %5.2f/%5.2f"
                      % (r0["F1"], r0["P"], r0["R"], r0["type"],
                         r0["model_len"], r0["gold_len"]))
            best = (None, -1, None)
            for th in ths:
                r = score(decide_dual(tp, bp, th), gold, mask)
                if r and r["F1"] > best[1]:
                    best = (th, r["F1"], r)
            if best[2]:
                r = best[2]
                print("  新口径 双头 th=%.2f   : F1 %.4f  P %.4f  R %.4f  "
                      "type %.4f  IoU %.4f  e2e %.4f  均句 %5.2f/%5.2f"
                      % (best[0], r["F1"], r["P"], r["R"], r["type"],
                         r["IoU"], r["e2e"], r["model_len"], r["gold_len"]))
            report.setdefault(mname, {})[tag] = {
                "typehead": r0, "dual": best[2], "dual_thresh": best[0]}
        del model

    with open(os.path.join(BASE, args.out), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("\n-> %s" % args.out)


if __name__ == "__main__":
    main()
