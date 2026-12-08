# -*- coding: utf-8 -*-
"""在**缓存的双头概率**上离线标定决策规则（秒级迭代）。

与 decide_search.py 的区别
--------------------------
decide_search.py 每次都要重跑 BERT 前向（10 分钟）。
本脚本读 `work/probs_cache/*.npz`（cache_probs.py 产出），
纯后处理搜索，可以放开扫几千组参数。

输出
----
每条规则在每个评测集上的 F1 / P / R / 类型 / 均句，
以及一条**跨评测集稳健**的推荐规则。
"""
import config_paths as _cfg
import os
import sys
import json
import glob
import argparse
import collections

import numpy as np

BASE = _cfg.BASE
LABELS = ["NONE", "，", "。", "？", "！"]
CACHE = os.path.join(BASE, "work", "probs_cache")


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
    e2e = int(((pb == 1) & (gb == 1) & (p == g)).sum()) / max(1, int(gb.sum()))

    def avg_len(mb):
        idx = np.where(mb == 1)[0]
        if len(idx) == 0:
            return 0.0
        return float(np.diff(np.concatenate([[-1], idx])).mean())
    return {"F1": f1, "P": prec, "R": rec, "type": tacc, "e2e": e2e,
            "model_len": avg_len(pb), "gold_len": avg_len(gb),
            "npred": int(pb.sum()), "ngold": int(gb.sum())}


# ---------------------------------------------------------------- 规则
def r_typehead(tp, bp, mask, **kw):
    return tp.argmax(axis=1).astype(np.int64)


def r_bnd(tp, bp, mask, th=0.5, **kw):
    pred = np.zeros(tp.shape[0], dtype=np.int64)
    isb = bp[:, 1] >= th
    if isb.any():
        pred[isb] = tp[isb, 1:].argmax(axis=1) + 1
    return pred


def r_combo(tp, bp, mask, th=0.5, mode="ratio", **kw):
    p_none = tp[:, 0]
    p_pmax = tp[:, 1:].max(axis=1)
    if mode == "ratio":
        s = bp[:, 1] * (p_pmax / np.maximum(1e-9, p_none + p_pmax))
    elif mode == "nonone":
        s = bp[:, 1] * (1.0 - p_none)
    else:
        s = bp[:, 1]
    pred = np.zeros(tp.shape[0], dtype=np.int64)
    isb = s >= th
    if isb.any():
        pred[isb] = tp[isb, 1:].argmax(axis=1) + 1
    return pred


def r_prior(tp, bp, mask, w=0.0, **kw):
    if w == 0.0:
        return tp.argmax(axis=1).astype(np.int64)
    lp = np.log(np.clip(tp, 1e-9, 1.0))
    lp[:, 0] += w
    lp -= lp.max(axis=1, keepdims=True)
    p = np.exp(lp)
    p /= p.sum(axis=1, keepdims=True)
    return p.argmax(axis=1).astype(np.int64)


def r_mix(tp, bp, mask, th=0.5, w=0.0, mode="ratio", **kw):
    """边界头定位置 + 类型头 NONE 先验重加权定类型。"""
    p_none = tp[:, 0]
    p_pmax = tp[:, 1:].max(axis=1)
    if mode == "ratio":
        s = bp[:, 1] * (p_pmax / np.maximum(1e-9, p_none + p_pmax))
    elif mode == "nonone":
        s = bp[:, 1] * (1.0 - p_none)
    else:
        s = bp[:, 1]
    pred = np.zeros(tp.shape[0], dtype=np.int64)
    isb = s >= th
    if isb.any():
        sub = tp[isb, 1:].copy()
        if w:
            lp = np.log(np.clip(sub, 1e-9, 1.0))
            # 提高「逗号」的相对权重（训练集逗号占比低于金标）
            lp[:, 0] += w * 0.20
            lp[:, 1] += w * 0.05
            sub = np.exp(lp)
        pred[isb] = sub.argmax(axis=1) + 1
    return pred


RULES = []
for th in [0.30, 0.40, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.93]:
    RULES.append(("bnd", r_bnd, {"th": th}))
for mode in ("bnd", "nonone", "ratio"):
    for th in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90]:
        RULES.append(("combo-" + mode, r_combo, {"th": th, "mode": mode}))
for w in [0.0, 0.3, 0.5, 0.8, 1.2, 1.6, 2.0, 2.5, 3.0]:
    RULES.append(("prior", r_prior, {"w": w}))
for mode in ("ratio", "nonone"):
    for th in [0.30, 0.50, 0.70, 0.80]:
        for w in [0.0, 0.5, 1.0]:
            RULES.append(("mix-" + mode, r_mix, {"th": th, "w": w, "mode": mode}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="punct_bert_p9")
    ap.add_argument("--cache-dir", default=CACHE)
    ap.add_argument("--out", default=os.path.join(BASE, "work",
                                                  "rule_calib.json"))
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.cache_dir,
                                          "%s__*.npz" % args.model)))
    if not files:
        print("没有缓存文件：%s" % args.cache_dir)
        return
    print("模型 %s，缓存 %d 个评测集" % (args.model, len(files)))

    data = []
    for f in files:
        tag = os.path.basename(f).split("__", 1)[1].replace(".npz", "")
        d = np.load(f, allow_pickle=True)
        tp, bp = d["tp"], d["bp"]
        gold, valid = d["gold"], d["valid"]
        mask = (gold >= 0) & valid
        data.append((tag, tp, bp, gold, mask))
        print("  %-22s %7d 字" % (tag, len(tp)))

    # 规则 x 评测集
    table = collections.defaultdict(dict)
    for rname, fn, kw in RULES:
        for tag, tp, bp, gold, mask in data:
            r = metrics(fn(tp, bp, mask, **kw), gold, mask)
            if r:
                table[(rname, tuple(sorted(kw.items())))][tag] = r

    # 跨集稳健性：以各集 F1 的**最小值**为主指标，均值次之
    rows = []
    for (rname, kw), per in table.items():
        f1s = [v["F1"] for v in per.values()]
        rows.append((min(f1s), sum(f1s) / len(f1s), rname, kw, per))
    rows.sort(reverse=True)

    hdr = "%-14s %-26s %8s %8s %8s %9s %9s %9s" % (
        "规则", "参数", "minF1", "meanF1", "meanTyp", "均句偏差", "worst集", "meanF1集")
    print("\n" + hdr)
    print("-" * len(hdr))
    for mn, mean, rname, kw, per in rows[:15]:
        devs = []
        for tag, v in per.items():
            devs.append(abs(v["model_len"] - v["gold_len"]))
        worst = min(per.items(), key=lambda kv: kv[1]["F1"])
        bestf = max(per.items(), key=lambda kv: kv[1]["F1"])
        print("%-14s %-26s %8.4f %8.4f %8.4f %9.2f %9s %9s" % (
            rname, str(dict(kw)), mn, mean,
            sum(v["type"] for v in per.values()) / len(per),
            sum(devs) / len(devs),
            worst[0][:12], bestf[0][:12]))

    # 现行基准
    base = table[("prior", (("w", 0.0),))]
    if base:
        b_f1 = [v["F1"] for v in base.values()]
        print("\n现行基准（类型头 argmax）：minF1 %.4f  meanF1 %.4f"
              % (min(b_f1), sum(b_f1) / len(b_f1)))
        for tag, v in sorted(base.items()):
            print("   %-20s F1 %.4f  P %.4f R %.4f  type %.4f  均句 %.2f/%.2f"
                  % (tag, v["F1"], v["P"], v["R"], v["type"],
                     v["model_len"], v["gold_len"]))

    out = {}
    for (rname, kw), per in table.items():
        out.setdefault(rname, {})[json.dumps(dict(kw), ensure_ascii=False)] = {
            k: {kk: float(vv) for kk, vv in v.items()} for k, v in per.items()}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("\n-> %s" % args.out)


if __name__ == "__main__":
    main()
