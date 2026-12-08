# -*- coding: utf-8 -*-
"""双头决策评测：类型头 vs 边界头。

发现的根因（2026-10-29）
-----------------------
`train_punct_bert.py` 训练时对**类型头**用了类别权重：

    wt = torch.ones(NL); wt[0] = 0.25     # NONE 类的权重被压到 1/4

含义：模型在「本该是 NONE 的位置却预测成标点」时，受到的惩罚只有
正常位置的 1/4 ⇒ **系统性偏向预测标点** ⇒ 过度断句。

这正好解释实测现象：
    p9 evalB_98  模型均句 5.01 / 金标均句 7.32
    p9 evalD     模型均句 4.87 / 金标均句 7.74
且 `none_veto`（按 p(NONE) 过滤）完全不触发 —— 因为 p(NONE) 从来
就不高，模型确实是在「自信地」预测标点。

而**边界头**（head_bnd，二分类）用的是**无权重**的交叉熵
（`lossf_b = nn.CrossEntropyLoss(ignore_index=-100)`），
它的训练目标没有被扭曲 —— 但此前**从未被任何推理路径使用过**
（pseudo_label / eval_punct_sets / calib_thresholds 全部只取类型头）。

本脚本对比三条决策路径：
  A) 类型头 argmax                —— 现行做法
  B) 边界头定「是不是句界」+ 类型头在 4 类标点里定「是什么标点」
  C) 边界头概率直接做阈值决策（标定阈值）

用法：
    python eval_dual_head.py --models punct_bert_p9.pt \
        --evals work/evalA_jj.npz,work/evalB_98.npz
"""
import os
import re
import sys
import json
import argparse
import collections

import numpy as np
import torch
import torch.nn.functional as F

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
LABELS = ["NONE", "，", "。", "？", "！"]


# ---------------------------------------------------------------- 推理
def infer_dual(model, tokenizer, chars, max_len=256, stride=224, batch=24):
    """返回 (type_probs[N,5], bnd_probs[N,2], valid[N])。"""
    from bert_fast import CharTokenizer
    tk = CharTokenizer(tokenizer)
    n = len(chars)
    tp = np.zeros((n, 5), dtype=np.float32)
    bp = np.zeros((n, 2), dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    if n == 0:
        return tp, bp, valid

    wins = []
    s = 0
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
            pt = F.softmax(lt, dim=-1).numpy()
            pb = F.softmax(lb, dim=-1).numpy()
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
    x = z["test_x"]
    y = z["test_y"]
    chars = [inv.get(int(i), "\n") for i in x]
    return chars, y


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
        if len(idx) == 0:
            return 0.0
        return float(np.diff(np.concatenate([[-1], idx])).mean())

    # 端到端：既在正确位置、类型也对
    e2e = int(((pb == 1) & (gb == 1) & (p == g)).sum()) / max(1, int(gb.sum()))
    return {"F1": f1, "P": prec, "R": rec, "type": tacc, "IoU": iou,
            "model_len": avg_len(pb), "gold_len": avg_len(gb),
            "e2e": e2e, "npred": int(pb.sum()), "ngold": int(gb.sum())}


def decide_type(tp):
    """A) 类型头 argmax。"""
    return tp.argmax(axis=1).astype(np.int64)


def decide_dual(tp, bp, thresh=0.5):
    """B) 边界头定位置，类型头定类型。

    边界：p(bnd=1) >= thresh
    类型：在 4 类标点（1..4）里取 argmax；全 0 则退化为 NONE
    """
    pred = np.zeros(tp.shape[0], dtype=np.int64)
    isb = bp[:, 1] >= thresh
    if isb.any():
        sub = tp[isb, 1:]
        pred[isb] = sub.argmax(axis=1) + 1
    return pred


def decide_bnd_only(bp, thresh=0.5):
    """C) 只用边界头，类型固定为逗号（最朴素）。"""
    pred = np.zeros(bp.shape[0], dtype=np.int64)
    pred[bp[:, 1] >= thresh] = 1
    return pred


def fmt(r):
    if r is None:
        return "无有效标签"
    return ("F1 %.4f  P %.4f  R %.4f  type %.4f  IoU %.4f  e2e %.4f  "
            "均句 %5.2f/%5.2f" % (r["F1"], r["P"], r["R"], r["type"],
                                  r["IoU"], r["e2e"], r["model_len"],
                                  r["gold_len"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="punct_bert_p9.pt")
    ap.add_argument("--evals", default="work/evalA_jj.npz,work/evalB_98.npz,"
                                      "work/evalD_consistent.npz,"
                                      "work/evalE_gold.npz,work/evalF_trad.npz")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-chars", type=int, default=80000)
    ap.add_argument("--out", default="work/dual_head_report.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    sys.path.insert(0, BASE)
    import train_punct_bert as T
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(T.BERT_DIR)

    evals = [p for p in args.evals.split(",") if p.strip() and os.path.exists(p)]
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
        print("\n" + "=" * 78)
        print("模型: %s" % mname)
        print("=" * 78)

        for ep in evals:
            chars, gold = load_set(ep)
            if args.max_chars and len(chars) > args.max_chars:
                chars = chars[:args.max_chars]
                gold = gold[:args.max_chars]
            tp, bp, valid = infer_dual(model, tok, chars)
            mask = (gold >= 0) & valid
            tag = os.path.basename(ep).replace(".npz", "")
            print("\n--- %s (%d 字) ---" % (tag, len(chars)))

            rA = metrics(decide_type(tp), gold, mask)
            print("  A 类型头 argmax        : %s" % fmt(rA))

            # 边界头概率分布诊断
            pb1 = bp[:, 1]
            gb = (gold > 0) & mask
            print("     p(bnd) 均值 %.4f | gold 句界处 %.4f | gold 非句界处 %.4f"
                  % (pb1[mask].mean(), pb1[gb].mean() if gb.any() else -1,
                     pb1[mask & ~gb].mean()))

            best = (None, -1)
            for th in [0.20, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70,
                       0.80, 0.90]:
                rB = metrics(decide_dual(tp, bp, th), gold, mask)
                rC = metrics(decide_bnd_only(bp, th), gold, mask)
                if rB["F1"] > best[1]:
                    best = (th, rB["F1"], rB, rC)
            th, f1, rB, rC = best
            print("  B 双头（边界头定位置）  thresh=%.2f : %s" % (th, fmt(rB)))
            print("  C 纯边界头（类型恒逗号）: %s" % fmt(rC))
            report.setdefault(mname, {})[tag] = {
                "A_typehead": rA, "B_dual_best": rB, "B_thresh": th,
                "C_bnd_only": rC}

        del model

    with open(os.path.join(BASE, args.out), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("\n-> %s" % args.out)


if __name__ == "__main__":
    main()
