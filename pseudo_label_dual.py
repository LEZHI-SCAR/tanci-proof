# -*- coding: utf-8 -*-
"""用**双头规则**重跑伪标签（切断自标注放大回路）。

问题
----
旧版伪标签用**类型头 argmax** 判定「这里有标点」，
而类型头训练时 NONE 类权重被压到 0.25 ⇒ 系统性偏向标点 ⇒ **过度断句**。

实测（diag_sent_density.py）：
  韵句金标（《榴花梦》1998 版）句界间隔分布：间隔=7 占 95.6%，
    间隔<=4 仅占 0.1%
  伪标签（pseudo_p9）间隔分布：间隔=7 只占 27.3%，间隔<=4 占 14.6%
  => 伪标签的断句粒度**比金标碎得多**

自标注放大回路
--------------
    过度断句的模型 -> 产出过度断句的伪标签 -> 伪标签再训模型
    -> 模型进一步过度断句

本脚本用双头规则（边界头定位置 + 类型头定类型）重跑伪标签，
产出的 `work/pseudo_p10/` 断句粒度应与韵句金标一致。

与 pseudo_label.py 的差别
-------------------------
只有**决策**不同：位置由边界头 p(bnd) 决定，类型由类型头决定。
语料扫描、置信度判据、min-gap 抑制全部复用（scan_sources / read_text / to_chars）。
"""
import config_paths as _cfg
import os
import re
import sys
import json
import glob
import argparse
import collections

import numpy as np
import torch

BASE = _cfg.BASE
sys.path.insert(0, BASE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(BASE, "models",
                                                    "punct_bert_p9.pt"))
    ap.add_argument("--out", default=os.path.join(BASE, "work", "pseudo_p10"))
    ap.add_argument("--bnd-thresh", type=float, default=0.60)
    ap.add_argument("--conf", type=float, default=0.20)
    ap.add_argument("--min-gap", type=int, default=2)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--limit-per-book", type=int, default=120000)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)

    import pseudo_label as PL
    import train_punct_bert as T
    from transformers import AutoTokenizer
    from punct_decide import decide

    tokenizer = AutoTokenizer.from_pretrained(T.BERT_DIR)
    ck = torch.load(args.model, map_location="cpu", weights_only=False)
    model = T.BertPunct(T.BERT_DIR)
    model.load_state_dict(ck["state"])
    model.eval()
    print("模型: %s  边界阈值: %.2f" % (os.path.basename(args.model),
                                        args.bnd_thresh))

    # ---- 语料扫描（复用 pseudo_label 的逻辑）----
    vocab = {"\n": 0}
    records = []
    src_map = PL.scan_sources()
    for name, _dirname, _subdir, _pat in PL.TARGET_SOURCES:
        files = src_map.get(name, [])
        if not files:
            continue
        for p in files:
            chars = PL.to_chars(PL.read_text(p))
            if len(chars) < 2000:
                continue
            take = chars[:args.limit_per_book]
            records.append((name, os.path.basename(p), take))
            for c in take:
                if c not in vocab:
                    vocab[c] = len(vocab)
    print("共 %d 个文本片段，词表 %d" % (len(records), len(vocab)))
    with open(os.path.join(args.out, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)

    total_chars = total_lbl = 0
    n_done = n_skip = 0
    interval = collections.Counter()
    for i, (name, fn, chars) in enumerate(records):
        safe_book = re.sub(r"[^\w]", "_", name)
        safe_fn = re.sub(r"[^\w]", "_", os.path.splitext(fn)[0])[:40]
        dst = os.path.join(args.out, "%s__%s.npz" % (safe_book, safe_fn))
        if args.resume and os.path.exists(dst):
            try:
                z = np.load(dst, allow_pickle=True)
                x, y = z["x"], z["y"]
                total_chars += len(x)
                total_lbl += int((y > 0).sum())
                idx = np.where(y > 0)[0]
                for a, b in zip(idx[:-1], idx[1:]):
                    interval[int(b - a)] += 1
                n_skip += 1
                continue
            except Exception:
                pass

        tp, bp, valid = PL.infer_probs_dual(model, tokenizer, chars)
        pred = decide(tp, bp, bnd_thresh=args.bnd_thresh)
        p_none = tp[:, 0]
        pmax = tp.max(axis=1)
        conf = np.where(pred > 0, pmax - p_none, 0.0)

        y = np.full(len(chars), -100, dtype=np.int64)
        cand = [(float(conf[k]), k) for k in range(len(chars))
                if valid[k] and pred[k] > 0 and conf[k] >= args.conf]
        cand.sort(reverse=True)
        picked = []
        for c, k in cand:
            if all(abs(k - q) > args.min_gap for _c2, q in picked):
                picked.append((c, k))
        for _c, k in picked:
            y[k] = pred[k]

        idx = np.where(y > 0)[0]
        for a, b in zip(idx[:-1], idx[1:]):
            interval[int(b - a)] += 1

        x = np.array([vocab.get(c, 0) for c in chars], dtype=np.int32)
        np.savez_compressed(dst, x=x, y=y)
        total_chars += len(chars)
        total_lbl += int((y > 0).sum())
        n_done += 1
        if (i + 1) % 20 == 0:
            print("   [%3d/%3d] %-18s %-26s %7d 字  采纳 %6d (%.1f%%)"
                  % (i + 1, len(records), name[:18], fn[:26], len(chars),
                     int((y > 0).sum()),
                     100.0 * int((y > 0).sum()) / max(1, len(chars))), flush=True)

    print("\n合计 %d 字，采纳伪标签 %d (%.1f%%)，新算 %d 段 / 复用 %d 段"
          % (total_chars, total_lbl, 100.0 * total_lbl / max(1, total_chars),
             n_done, n_skip))
    tot = sum(interval.values()) or 1
    top = sorted(interval.items(), key=lambda kv: -kv[1])[:10]
    print("句界间隔分布 top10: %s"
          % {k: "%.1f%%" % (100.0 * v / tot) for k, v in top})
    le4 = sum(v for k, v in interval.items() if k <= 4) / tot
    le7 = sum(v for k, v in interval.items() if k <= 7) / tot
    print("间隔<=4 占 %.1f%%   间隔<=7 占 %.1f%%" % (100.0 * le4, 100.0 * le7))
    print("（对照：韵句金标 间隔=7 占 95.6%，间隔<=4 仅 0.1%）")


if __name__ == "__main__":
    main()
