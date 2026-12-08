"""BERT MLM 判别力批量实测（高效版）。

同时支持：
  - 基础 bert-base-chinese
  - 领域微调后的模型（models/bert_tanci）

批量遮蔽：把一句话的每个位置分别遮蔽，但用 batch 一次前向。
"""
import os, sys, json, time, random
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM

BASE = r"D:\Program Files\WorkBuddy\bshtmp"


def evaluate(model_dir, n_sents=40, batch=32, max_len=64):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForMaskedLM.from_pretrained(model_dir, use_safetensors=False)
    model.eval()
    torch.set_num_threads(8)

    t = open(r"D:\文稿夹\新书\再生缘-陈端生.txt", encoding="utf-8").read()
    i = t.find("第一回"); i = t.find("第一回", i + 10)
    body = t[i:].replace("\n", "")
    sents = [s for s in body.split("。") if 14 <= len(s) <= 22][:n_sents]

    K = [1, 3, 5, 8, 20]
    hits = {k: 0 for k in K}
    total = 0
    t0 = time.time()
    examples = []
    for s in sents:
        for pos in range(1, min(len(s) - 1, 12)):
            ch = s[pos]
            if not ("\u4e00" <= ch <= "\u9fff"):
                continue
            masked = s[:pos] + "[MASK]" + s[pos + 1:]
            enc = tok(masked, return_tensors="pt", truncation=True, max_length=max_len)
            with torch.no_grad():
                logits = model(**enc).logits[0, pos]
            ids = torch.argsort(logits, descending=True)[:20].tolist()
            toks = [tok.convert_ids_to_tokens(x) for x in ids]
            total += 1
            for k in K:
                if ch in toks[:k]:
                    hits[k] += 1
            if len(examples) < 10:
                examples.append(f"   '{s[:14]}' 遮蔽 '{ch}' -> {toks[:5]}")
    dt = time.time() - t0
    print(f"[{os.path.basename(model_dir)}] 测 {total} 字，耗时 {dt:.1f}s")
    for e in examples:
        print(e)
    for k in K:
        print(f"   真字 top-{k:2d}: {hits[k]}/{total} = {hits[k]/max(total,1)*100:.1f}%")
    return hits, total


if __name__ == "__main__":
    dirs = sys.argv[1:] or [os.path.join(BASE, "models", "bert")]
    for d in dirs:
        if os.path.isdir(d):
            evaluate(d)
            print()
