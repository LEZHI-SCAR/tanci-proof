# -*- coding: utf-8 -*-
"""双头标点决策的**统一实现**。

背景：为什么要双头
------------------
模型有两个头：
  * `head_type`（5 类）：NONE / ， / 。 / ？ / ！
  * `head_bnd` （2 类）：不是句界 / 是句界

旧版推理（`bert_infer.predict_units`、`pseudo_label`、`eval_punct_sets`）
**只用类型头**做句界判定。问题在于训练时类型头用了类别权重
`wt[0] = 0.25`（NONE 类权重被压到 1/4），模型在「本该 NONE 却预测标点」
时只受 1/4 惩罚 ⇒ **系统性偏向预测标点** ⇒ 过度断句。

实测（p9）：
  evalB_98  类型头 argmax  P=0.670 R=0.981  均句 5.00（金标 7.32）
  evalD     类型头 argmax  P=0.576 R=0.953  均句 4.79（金标 7.92）
  而边界头 p(bnd) 在 gold 句界处 0.95、非句界处 0.06 —— 分离度近乎完美。

所以：**句界位置由边界头决定，标点类型由类型头决定**。

决策规则
--------
    is_boundary(i) = p_bnd(i) >= bnd_thresh
    type(i)        = argmax over {，。？！} of p_type(i)   （仅当 is_boundary）

阈值标定
--------
各评测集的最优阈值不同（evalA 0.80 / evalB 0.85 / evalD 0.90 /
evalE 0.30 / evalF 0.40），但**不能按评测集调参**（那是拿测试集调参）。
这里采用**目标域自适应阈值**：用无标点的输入文本自身的统计量
（模型预测的句界密度）来反推阈值 —— 见 `calibrate_threshold`。

这是本模块的核心贡献：**推理期零标注依赖**。
"""
import config_paths as _cfg
import os
import sys

import numpy as np

BASE = _cfg.BASE
LABELS = ["NONE", "，", "。", "？", "！"]


# ---------------------------------------------------------------- 概率提取
def char_probs_dual(model, tokenizer, chars, max_len=256, stride=224,
                    batch=24, tk=None):
    """返回 (type_probs[N,5], bnd_probs[N,2], valid[N])。

    与 `bert_fast.char_probs_batched` 同构的批量路径，
    只是额外返回边界头的概率。
    """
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

    import torch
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


# ---------------------------------------------------------------- 决策
def decide(tp, bp, bnd_thresh=0.5, type_prior=None, min_gap=0):
    """双头决策 -> 标签数组（0=NONE，1..4=标点）。

    type_prior
        4 维先验权重（对应 ，。？！），在 logit 空间做平移，
        只影响标点**类型**的比例，不影响「哪里该断」。
    min_gap
        两个句界之间的最小字符间隔（标点不会连着出现）。
        0 = 不限制。
    """
    n = tp.shape[0]
    pred = np.zeros(n, dtype=np.int64)
    isb = bp[:, 1] >= bnd_thresh
    if isb.any():
        sub = tp[isb, 1:].copy()
        if type_prior is not None:
            lp = np.log(np.clip(sub, 1e-9, 1.0))
            lp += np.log(np.clip(np.asarray(type_prior, dtype=np.float64),
                                 1e-6, None))[None, :]
            sub = np.exp(lp)
        pred[isb] = sub.argmax(axis=1) + 1
    if min_gap > 0:
        idx = np.where(pred > 0)[0]
        if len(idx) > 1:
            keep = [idx[0]]
            for k in idx[1:]:
                if k - keep[-1] >= min_gap:
                    keep.append(k)
                else:
                    # 距离太近：保留置信度更高（p_bnd 更大）的那个
                    if bp[k, 1] > bp[keep[-1], 1]:
                        keep[-1] = k
            newp = np.zeros(n, dtype=np.int64)
            newp[np.array(keep)] = pred[np.array(keep)]
            pred = newp
    return pred


# ---------------------------------------------------------------- 阈值自适应
def calibrate_threshold(tp, bp, target_density=None, lo=0.20, hi=0.95,
                        n_grid=76):
    """**无标注**的阈值标定：按目标句界密度反推阈值。

    动机
    ----
    固定阈值在不同体裁上表现差异大（实测 0.30~0.90），
    但按评测集调阈值 = 拿测试集调参，不可用。

    本函数用**目标域自己的统计量**（无需人工标注）：
      * 弹词（七言韵文）句界密度约 14%（每 7 字一句）
      * 韵散混合体约 15%~16%
      * 散文白话约 5%~8%
    给出目标密度后，反解出使预测密度等于目标的阈值。

    target_density
        目标句界密度（句界数 / 汉字数）。None 则返回固定默认值。
    """
    if target_density is None:
        return 0.60
    grid = np.linspace(lo, hi, n_grid)
    best, bestd = None, 1e9
    for th in grid:
        isb = bp[:, 1] >= th
        d = isb.sum() / max(1, len(bp))
        if d > target_density * 1.15:
            break
        diff = abs(d - target_density)
        if diff < bestd:
            bestd, best = diff, th
    return float(best) if best is not None else 0.60


def density_of(bp, thresh):
    """给定阈值下的预测句界密度。"""
    return float((bp[:, 1] >= thresh).sum()) / max(1, len(bp))


# ---------------------------------------------------------------- 评测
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
    e2e = int(((pb == 1) & (gb == 1) & (p == g)).sum()) / max(1, int(gb.sum()))

    def avg_len(mb):
        idx = np.where(mb == 1)[0]
        if len(idx) == 0:
            return 0.0
        return float(np.diff(np.concatenate([[-1], idx])).mean())
    return {"F1": f1, "P": prec, "R": rec, "type": tacc, "e2e": e2e,
            "model_len": avg_len(pb), "gold_len": avg_len(gb),
            "npred": int(pb.sum()), "ngold": int(gb.sum())}
