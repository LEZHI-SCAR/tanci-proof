# -*- coding: utf-8 -*-
"""验证批量推理与逐窗推理数值等价，并给出加速比。

用法:
    python verify_fast.py --model models/punct_bert_p8.pt --chars 8000
"""
import config_paths as _cfg
import os
import sys
import time
import argparse

import numpy as np
import torch

BASE = _cfg.BASE
sys.path.insert(0, BASE)

import train_punct_bert as T
from bert_fast import char_probs_batched, verify_fast
from pseudo_label import infer_probs_legacy

RE_HAN = __import__("re").compile(r"[㐀-䶿一-鿿豈-﫿]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(BASE, "models", "punct_bert_p8.pt"))
    ap.add_argument("--chars", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--text", default=None)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(T.BERT_DIR)
    ck = torch.load(args.model, map_location="cpu", weights_only=False)
    model = T.BertPunct(T.BERT_DIR)
    model.load_state_dict(ck["state"])
    model.eval()

    if args.text:
        raw = open(args.text, encoding="utf-8", errors="ignore").read()
    else:
        raw = open(os.path.join(BASE, "work", "docx", "笔生花_精校本_第七回.txt"),
                   encoding="utf-8", errors="ignore").read()
    chars = [c for c in raw if RE_HAN.match(c) or c == "\n"][:args.chars]
    print("样本 %d 字" % len(chars))

    t0 = time.time()
    p1, v1 = infer_probs_legacy(model, tokenizer, chars, max_len=256, stride=224)
    t1 = time.time() - t0

    t0 = time.time()
    p2, v2 = char_probs_batched(model, tokenizer, chars, max_len=256,
                                 stride=224, batch=args.batch)
    t2 = time.time() - t0

    d = float(np.abs(p1 - p2).max())
    same = bool((v1 == v2).all())
    print("逐窗: %.2fs (%.0f 字/s)" % (t1, len(chars) / max(1e-9, t1)))
    print("批量: %.2fs (%.0f 字/s)  batch=%d" % (t2, len(chars) / max(1e-9, t2), args.batch))
    print("加速比: %.2fx" % (t1 / max(1e-9, t2)))
    print("最大绝对误差: %.3e   valid 一致: %s" % (d, same))
    ok = (d < 1e-4) and same
    print("结论:", "等价 ✓" if ok else "不等价 ✗")
    # 预测标签一致性
    a1 = p1.argmax(axis=1); a2 = p2.argmax(axis=1)
    agree = float((a1 == a2).mean())
    print("argmax 一致率: %.6f" % agree)


if __name__ == "__main__":
    main()
