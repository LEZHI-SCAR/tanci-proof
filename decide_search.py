# -*- coding: utf-8 -*-
"""决策规则搜索：在缓存的双头概率上离线搜索最优断句规则。

背景
----
`train_punct_bert.py` 训练时对类型头用了类别权重 `wt[0] = 0.25`
（NONE 类权重被压到 1/4），导致类型头**系统性偏向预测标点**：
实测 p9 在 evalB_98 上类型头 argmax 的精确率仅 0.67、召回 0.98
（均句 5.00 vs 金标 7.32），即**过度断句**。

而训练目标未被扭曲的**边界头**（二分类、无类别权重）分离度极佳：
gold 句界处 p(bnd)=0.95，非句界处 p(bnd)=0.06。

本脚本在**同一批缓存概率**上比较多种决策规则，选出 F1 最高且均句
最贴近金标的规则（推理侧零成本，可直接用于成品生成）。

规则族
------
  R0  类型头 argmax                          （现行做法）
  R1  边界头阈值 + 类型头定类型
  R2  综合分 s = p_bnd * (1 - p_none_type)，阈值切
  R3  综合分 s = p_bnd * p_punct_max / (p_none + p_punct_max)，阈值切
  R4  类型头 + NONE 先验重加权（等价于校准后的 argmax）
  R5  R2 的分数 + 动态规划的 7 字韵律约束（可选）
"""
import config_paths as _cfg
import os
import sys
import json
import argparse
import itertools

import numpy as np
import torch

BASE = _cfg.BASE
LABELS = ["NONE", "，", "。", "？", "！"]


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


def metrics(pred, gold, mask):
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
            "e2e": e2e, "model_len": avg_len(pb), "gold_len": avg_len(gb)}


# ---------------- 规则 ----------------
def r0(tp, bp, gold, mask, **kw):
    return tp.argmax(axis=1).astype(np.int64)


def r1(tp, bp, gold, mask, thresh=0.5, **kw):
    pred = np.zeros(tp.shape[0], dtype=np.int64)
    isb = bp[:, 1] >= thresh
    if isb.any():
        pred[isb] = tp[isb, 1:].argmax(axis=1) + 1
    return pred


def _score(tp, bp, mode):
    p_none = tp[:, 0]
    p_pmax = tp[:, 1:].max(axis=1)
    if mode == "bnd":
        return bp[:, 1]
    if mode == "bnd_x_nonone":
        return bp[:, 1] * (1.0 - p_none)
    if mode == "bnd_x_ratio":
        return bp[:, 1] * (p_pmax / np.maximum(1e-9, p_none + p_pmax))
    if mode == "bnd_only":
        return bp[:, 1]
    raise ValueError(mode)


def r2(tp, bp, gold, mask, thresh=0.5, score="bnd_x_nonone", **kw):
    pred = np.zeros(tp.shape[0], dtype=np.int64)
    s = _score(tp, bp, score)
    isb = s >= thresh
    if isb.any():
        pred[isb] = tp[isb, 1:].argmax(axis=1) + 1
    return pred


def r4(tp, bp, gold, mask, w=0.0, **kw):
    """类型头 + NONE 先验重加权（w>0 压低 NONE 相对权重）。"""
    if w == 0.0:
        return tp.argmax(axis=1).astype(np.int64)
    lp = np.log(np.clip(tp, 1e-9, 1.0))
    lp[:, 0] += w
    lp -= lp.max(axis=1, keepdims=True)
    p = np.exp(lp)
    p /= p.sum(axis=1, keepdims=True)
    return p.argmax(axis=1).astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="punct_bert_p8.pt,punct_bert_p9.pt")
    ap.add_argument("--evals", default="work/evalA_jj.npz,work/evalB_98.npz,"
                                      "work/evalD_consistent.npz,"
                                      "work/evalE_gold.npz,work/evalF_trad.npz")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-chars", type=int, default=80000)
    ap.add_argument("--out", default="work/decide_search.json")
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
            print("跳过（不存在）", mname)
            continue
        ck = torch.load(mp, map_location="cpu", weights_only=False)
        model = T.BertPunct(T.BERT_DIR)
        model.load_state_dict(ck["state"])
        model.eval()
        print("\n" + "#" * 76)
        print("# 模型 %s" % mname)
        print("#" * 76)
        for ep in evals:
            chars, gold = load_set(ep)
            if args.max_chars and len(chars) > args.max_chars:
                chars, gold = chars[:args.max_chars], gold[:args.max_chars]
            tp, bp, valid = infer_dual(model, tok, chars)
            mask = (gold >= 0) & valid
            tag = os.path.basename(ep).replace(".npz", "")
            rows = []
            # R0
            r = metrics(r0(tp, bp, gold, mask), gold, mask)
            rows.append(("R0 类型头argmax", 0.0, r))
            # R1 边界头阈值
            for th in [0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.93, 0.95]:
                r = metrics(r1(tp, bp, gold, mask, thresh=th), gold, mask)
                rows.append(("R1 边界头阈值", th, r))
            # R2 综合分
            for sm in ["bnd", "bnd_x_nonone", "bnd_x_ratio"]:
                for th in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9]:
                    r = metrics(r2(tp, bp, gold, mask, thresh=th, score=sm),
                                gold, mask)
                    rows.append(("R2 " + sm, th, r))
            # R4 NONE 先验加权
            for w in [0.0, 0.3, 0.5, 0.8, 1.2, 1.6, 2.0, 3.0]:
                r = metrics(r4(tp, bp, gold, mask, w=w), gold, mask)
                rows.append(("R4 NONE先验加权", w, r))
            rows.sort(key=lambda t: -t[2]["F1"])
            print("\n--- %s ---" % tag)
            print("  %-22s %8s %8s %8s %8s %9s %9s %9s" % (
                "规则", "参数", "F1", "P", "R", "type", "模型均句", "金标均句"))
            for nm, pr, r in rows[:6]:
                print("  %-22s %8.2f %8.4f %8.4f %8.4f %9.4f %9.2f %9.2f" % (
                    nm, pr, r["F1"], r["P"], r["R"], r["type"],
                    r["model_len"], r["gold_len"]))
            # 基准行
            r0m = [x for x in rows if x[0].startswith("R0")][0][2]
            print("  %-22s %8s %8.4f %8.4f %8.4f %9.4f %9.2f %9.2f  <= 基准" % (
                "R0(现行)", "-", r0m["F1"], r0m["P"], r0m["R"], r0m["type"],
                r0m["model_len"], r0m["gold_len"]))
            best = rows[0]
            report.setdefault(mname, {})[tag] = {
                "best_rule": best[0], "best_param": best[1], "best": best[2],
                "baseline_R0": r0m}
        del model

    with open(os.path.join(BASE, args.out), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("\n-> %s" % args.out)


if __name__ == "__main__":
    main()
