# -*- coding: utf-8 -*-
"""步骤 E-3 候选判定头的统一评测。

════════════════════════════════════════════════════════════════════
两套「位置口径」同时报告（**必须同时看，否则不可比**）
════════════════════════════════════════════════════════════════════
  自由位口径 (free) ：预测边界 = p(bnd=1) >= thresh
                      —— 模型从零猜断句位置（= p10 的做法）
  候选位口径 (cand) ：预测边界 = p(bnd=1) >= thresh **且 该位置是格律候选**
                      —— 格律先验做**硬约束**，模型只判「候选里哪些真」
  ⇒ 差值 = 格律先验的净收益

对 free 模式的模型也报 cand 口径 ⇒ 分离「模型能力」与「先验约束」的贡献。

════════════════════════════════════════════════════════════════════
句长统计口径（**沿用 lhm_v98_punct_spec.py**，与手册 §8.1 成品基线可比）
════════════════════════════════════════════════════════════════════
  句子 = 两个标点之间的汉字串；**换行也断句**（句子不跨行）
  指标：句数 / 句均字数 / 7 字句占比 / 1~3 字碎句占比 / 句长中位

  参照底数（手册 §8.1）：
    模型版成品  7 字句 31.4%、句长中位 6、均值 5.07、碎句 25.8%
    晋江版真值 7 字句 99.5%、句长中位 7、均值 7.00、碎句 ≈0

════════════════════════════════════════════════════════════════════
窗口策略
════════════════════════════════════════════════════════════════════
**按行分块**（连续若干整行，总长 ≤ max_len-2），而不是定长滑窗。
  理由：句长统计要求「句子不被窗口切断」，定长滑窗会在每 224 字符处
  强行切断句子 ⇒ 系统性污染句长分布。
  跨窗的那一句会在窗末 flush（占比 ~1/224 ≈ 0.4%），已在文档中注明。
"""
import config_paths as _cfg
import os
import sys
import json
import argparse

import numpy as np
import torch
import torch.nn.functional as F

BASE = _cfg.BASE
sys.path.insert(0, BASE)

LABELS = ["NONE", "，", "。", "？", "！"]
NL = len(LABELS)


# ----------------------------------------------------------------------
# 句长统计（口径同 lhm_v98_punct_spec.py）
# ----------------------------------------------------------------------
def sentence_stats(n, boundary, newline):
    """返回 (句长 list)。

    boundary[i] = True ⇒ 该字是句末（挂标点）
    newline[i]  = True ⇒ 该字是换行（也断句）
    """
    lens = []
    cur = 0
    for i in range(n):
        if newline[i]:
            if cur:
                lens.append(cur)
                cur = 0
            continue
        cur += 1
        if boundary[i]:
            lens.append(cur)
            cur = 0
    if cur:
        lens.append(cur)
    return lens


def length_report(lens):
    if not lens:
        return {"n_sent": 0, "mean": 0.0, "median": 0.0, "p7": 0.0, "frag": 0.0}
    a = np.array(lens, dtype=np.float64)
    n = len(a)
    return {
        "n_sent": n,
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p7": float((a == 7).mean()),
        "frag": float(((a >= 1) & (a <= 3)).mean()),
        "p5": float((a == 5).mean()),
    }


# ----------------------------------------------------------------------
# 推理
# ----------------------------------------------------------------------
def _windows_by_line(x, max_len):
    """按整行分块的窗口索引区间列表。"""
    nl = [i for i in range(len(x)) if x[i] == 0]
    wins = []
    s = 0
    for e in nl:
        if e - s + 1 >= max_len - 1:
            # 单行超长：硬切
            for k in range(s, e, max_len - 1):
                wins.append((k, min(e, k + max_len - 1)))
            s = e
            continue
        if e - s + 2 >= max_len - 1:
            wins.append((s, e + 1))
            s = e + 1
        else:
            continue
    if s < len(x):
        wins.append((s, len(x)))
    return wins


@torch.no_grad()
def infer_probs(model, tokenizer, enc, x, c, max_len=256, limit=None):
    """返回 (probs[N,5], bprobs[N,2], valid[N])。"""
    n = len(x) if limit is None else min(len(x), limit)
    probs = np.zeros((n, NL), dtype=np.float32)
    bprobs = np.zeros((n, 2), dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    from train_cand_punct import encode_batch
    wins = _windows_by_line(x[:n], max_len)
    for (s, e) in wins:
        chunk = enc.chars(x[s:e])
        zeros = np.zeros(e - s, dtype=np.int64)
        ids, labs, cid, head_pos = encode_batch(tokenizer, chunk, zeros, zeros, max_len)
        ids_t = torch.tensor([ids], dtype=torch.long)
        attn_t = torch.ones(1, len(ids), dtype=torch.long)
        can_t = torch.tensor([cid], dtype=torch.long)
        lt, lb = model(ids_t, attn_t, can_t)
        pt = F.softmax(lt[0], dim=-1).numpy()
        pb = F.softmax(lb[0], dim=-1).numpy()
        for ci, hp in enumerate(head_pos):
            g = s + ci
            if g >= n:
                break
            probs[g] = pt[hp]
            bprobs[g] = pb[hp]
            valid[g] = True
    return probs, bprobs, valid


def _score(pred_pos, gold_pos, pred_type, gold_type):
    """位置级 P/R/F1 + 类型准确率 + 端到端。"""
    tp = len(pred_pos & gold_pos)
    fp = len(pred_pos - gold_pos)
    fn = len(gold_pos - pred_pos)
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    f1 = 2 * p * r / max(1e-9, p + r)
    type_hit = sum(1 for i in (pred_pos & gold_pos) if pred_type.get(i) == gold_type.get(i))
    type_acc = type_hit / max(1, len(gold_pos))
    e2e = type_hit / max(1, len(gold_pos))
    return p, r, f1, type_acc, e2e


def evaluate(model, tokenizer, enc, x, y, c, max_len=256, B=8, limit=None,
             cand_restrict=None, thresh=0.5, verbose=False, probs=None):
    """候选判定头评测。

    probs 非空时复用已算好的 (probs, bprobs, valid)，避免阈值扫描时重复推理。

    返回 dict，含：
      free_p/free_r/free_f1/free_type/free_e2e   —— 自由位口径
      cand_p/cand_r/cand_f1/cand_type/cand_e2e   —— 候选位口径
      cand_len/cand_p7/cand_frag/cand_median     —— 候选位口径的句长统计
      gold_len/gold_p7/gold_frag/gold_median     —— 真值句长统计
    """
    if probs is None:
        probs = infer_probs(model, tokenizer, enc, x, c, max_len, limit)
    probs, bprobs, valid = probs
    # ★ cand_restrict 原本是**死参数**（声明了从不生效）：
    #   以前无论传什么，「候选位口径」都恒为 True。
    #   现在显式实现，默认 True（与旧行为一致）。
    if cand_restrict is None:
        cand_restrict = True
    n = len(probs)
    x = x[:n]
    y = y[:n]
    c = c[:n]
    m = valid & (y >= 0)
    gold_pos = set(int(i) for i in np.where((y > 0) & m)[0])
    gold_type = {int(i): int(y[i]) for i in gold_pos}

    newline = (x[:n] == 0)
    gold_len = length_report(sentence_stats(n, (y[:n] > 0) & m, newline))

    out = {"n_chars": int(m.sum()), "n_gold": len(gold_pos)}
    for tag, restrict in (("free", False), ("cand", bool(cand_restrict))):
        sel = (bprobs[:, 1] >= thresh) & m
        if restrict:
            sel = sel & (c[:n] == 1)
        pred_pos = set(int(i) for i in np.where(sel)[0])
        pred_type = {}
        for i in pred_pos:
            pred_type[i] = int(probs[i, 1:].argmax() + 1)
        p, r, f1, ta, e2e = _score(pred_pos, gold_pos, pred_type, gold_type)
        out["%s_p" % tag] = p
        out["%s_r" % tag] = r
        out["%s_f1" % tag] = f1
        out["%s_type" % tag] = ta
        out["%s_e2e" % tag] = e2e
        out["%s_n" % tag] = len(pred_pos)
        if tag == "cand":
            lr = length_report(sentence_stats(n, sel, newline))
            out["cand_len"] = lr["mean"]
            out["cand_median"] = lr["median"]
            out["cand_p7"] = lr["p7"]
            out["cand_frag"] = lr["frag"]
            out["cand_n_sent"] = lr["n_sent"]
    out["gold_len"] = gold_len["mean"]
    out["gold_median"] = gold_len["median"]
    out["gold_p7"] = gold_len["p7"]
    out["gold_frag"] = gold_len["frag"]
    out["gold_n_sent"] = gold_len["n_sent"]
    out["thresh"] = thresh

    # 候选召回上限（真值标点中有多少落在候选上）
    cand_mask = c[:n] == 1
    out["cand_recall"] = float((cand_mask & (y[:n] > 0) & m).sum()) / max(1, len(gold_pos))
    out["cand_density"] = float(cand_mask.sum()) / max(1, len(gold_pos))
    return out


def threshold_scan(model, tokenizer, enc, x, y, c, max_len=256, B=8,
                   limit=None, grid=None):
    """边界阈值扫描（两种口径各给一条曲线）。

    ⚠️ **推理只做一次**，阈值扫描复用同一份概率 ⇒ 避免 9 倍推理开销。
    """
    if grid is None:
        grid = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    probs = infer_probs(model, tokenizer, enc, x, c, max_len, limit)
    rows = []
    for th in grid:
        m = evaluate(model, tokenizer, enc, x, y, c, max_len, B, limit,
                     thresh=th, probs=probs)
        rows.append({"thresh": th,
                     "free_f1": m["free_f1"], "free_p": m["free_p"], "free_r": m["free_r"],
                     "cand_f1": m["cand_f1"], "cand_p": m["cand_p"], "cand_r": m["cand_r"],
                     "cand_e2e": m["cand_e2e"], "cand_len": m["cand_len"],
                     "cand_p7": m["cand_p7"], "cand_frag": m["cand_frag"]})
    return rows


# ----------------------------------------------------------------------
# 独立评测入口
# ----------------------------------------------------------------------
def eval_ckpt(ckpt_path, data_dir=None, mode=None, max_len=256, B=8,
              limit=None, thresh=0.5, threads=9, verbose=True):
    """评测任意检查点（p10 / free / cand 统一口径）。"""
    import torch
    torch.set_num_threads(threads)
    from transformers import AutoTokenizer
    from train_cand_punct import CandPunct, CharEncoder, BERT_DIR
    data_dir = data_dir or os.path.join(BASE, "work", "lhm_cand_p10")
    tokenizer = AutoTokenizer.from_pretrained(BERT_DIR)
    vocab = json.load(open(os.path.join(data_dir, "vocab.json"), encoding="utf-8"))
    enc = CharEncoder(vocab)
    d = np.load(os.path.join(data_dir, "test.npz"))
    x, y, c = d["x"], d["y"], d["c"]

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck.get("cfg", {})
    use_cand = (mode or cfg.get("mode", "cand")) == "cand"
    model = CandPunct(BERT_DIR, use_cand=use_cand)
    missing = model.load_state_dict(ck["state"], strict=False)
    # ★ 必须 eval()：CandPunct.forward 里有 nn.Dropout(0.1)。
    #   漏掉它 ⇒ 主评测行是「带 dropout 的随机结果」，
    #   会与同一阈值的扫描行对不上（同 th=0.5 两行 F1 差 ~0.001）。
    model.eval()
    if verbose:
        print("载入 %s  mode=%s  缺省键 %s" % (os.path.basename(ckpt_path),
                                               "cand" if use_cand else "free",
                                               list(missing.missing_keys)))
    return evaluate(model, tokenizer, enc, x, y, c, max_len, B, limit, thresh=thresh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mode", choices=["cand", "free"], default=None)
    ap.add_argument("--data", default=os.path.join(BASE, "work", "lhm_cand_p10"))
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--thresh", type=float, default=0.5)
    ap.add_argument("--threads", type=int, default=9)
    ap.add_argument("--B", type=int, default=8, help="推理批大小")
    ap.add_argument("--scan", type=int, default=0, help=">0 则做阈值扫描，步长网格")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    m = eval_ckpt(args.ckpt, args.data, args.mode, args.max_len, B=args.B,
                   limit=args.limit, thresh=args.thresh, threads=args.threads)
    print("\n════ 候选判定头评测：%s ════" % os.path.basename(args.ckpt))
    print("  字符 %d   真值标点 %d   候选召回上限 %.4f   候选密度 %.3f"
          % (m["n_chars"], m["n_gold"], m["cand_recall"], m["cand_density"]))
    print("  【自由位口径】P %.4f  R %.4f  F1 %.4f  类型 %.4f  端到端 %.4f  (预测 %d)"
          % (m["free_p"], m["free_r"], m["free_f1"], m["free_type"], m["free_e2e"], m["free_n"]))
    print("  【候选位口径】P %.4f  R %.4f  F1 %.4f  类型 %.4f  端到端 %.4f  (预测 %d)"
          % (m["cand_p"], m["cand_r"], m["cand_f1"], m["cand_type"], m["cand_e2e"], m["cand_n"]))
    print("  【句长】候选位口径 均句 %.2f 中位 %.0f | 7字句 %.2f%% | 碎句 %.2f%% | 句数 %d"
          % (m["cand_len"], m["cand_median"], 100 * m["cand_p7"],
             100 * m["cand_frag"], m["cand_n_sent"]))
    print("  【句长】真值     均句 %.2f 中位 %.0f | 7字句 %.2f%% | 碎句 %.2f%% | 句数 %d"
          % (m["gold_len"], m["gold_median"], 100 * m["gold_p7"],
             100 * m["gold_frag"], m["gold_n_sent"]))

    scan = None
    if args.scan:
        print("\n════ 阈值扫描（推理只做一次）════")
        grid = [round(0.1 * i, 2) for i in range(2, 10)]
        model, tokenizer, enc, x, y, c = _load_all(args)
        probs = infer_probs(model, tokenizer, enc, x, c, args.max_len, args.limit)
        scan = []
        for th in grid:
            mm = evaluate(model, tokenizer, enc, x, y, c, args.max_len, args.B,
                          args.limit, thresh=th, probs=probs)
            scan.append({"thresh": th,
                         "free_f1": mm["free_f1"], "free_p": mm["free_p"],
                         "free_r": mm["free_r"], "cand_f1": mm["cand_f1"],
                         "cand_p": mm["cand_p"], "cand_r": mm["cand_r"],
                         "cand_e2e": mm["cand_e2e"], "cand_len": mm["cand_len"],
                         "cand_p7": mm["cand_p7"], "cand_frag": mm["cand_frag"]})
            print("  th=%.1f | 自由 F1 %.4f (P %.4f R %.4f) | 候选 F1 %.4f "
                  "(P %.4f R %.4f) | 端到端 %.4f | 均句 %.2f | 7字句 %.2f%% | 碎句 %.2f%%"
                  % (th, mm["free_f1"], mm["free_p"], mm["free_r"],
                     mm["cand_f1"], mm["cand_p"], mm["cand_r"], mm["cand_e2e"],
                     mm["cand_len"], 100 * mm["cand_p7"], 100 * mm["cand_frag"]))
        best = max(scan, key=lambda r: r["cand_f1"])
        print("  ★ 候选口径最优阈值 %.1f（F1 %.4f）" % (best["thresh"], best["cand_f1"]))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"ckpt": args.ckpt, "metrics": m, "scan": scan},
                      f, ensure_ascii=False, indent=2)
        print("\n-> %s" % args.out)


def _load_all(args):
    import torch
    torch.set_num_threads(args.threads)
    from transformers import AutoTokenizer
    from train_cand_punct import CandPunct, CharEncoder, BERT_DIR
    tokenizer = AutoTokenizer.from_pretrained(BERT_DIR)
    vocab = json.load(open(os.path.join(args.data, "vocab.json"), encoding="utf-8"))
    enc = CharEncoder(vocab)
    d = np.load(os.path.join(args.data, "test.npz"))
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    use_cand = (args.mode or ck.get("cfg", {}).get("mode", "cand")) == "cand"
    model = CandPunct(BERT_DIR, use_cand=use_cand)
    model.load_state_dict(ck["state"], strict=False)
    model.eval()
    x, y, c = d["x"], d["y"], d["c"]
    return model, tokenizer, enc, x, y, c


if __name__ == "__main__":
    main()
