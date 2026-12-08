"""BERT MLM 对清代弹词的判别力实测（修正版）。

之前结论「BERT 对清代弹词完全无判别力」需要重测，因为：
  1. 之前用简体模型 OCR 出的错字做测试，输入本身就不干净
  2. 之前用繁体模型时可能没走全词表概率
  3. 现在可以真正微调

实验设计：
  - 用《再生缘》的**干净**繁体文本，取若干句
  - 对每个字做 MLM 遮蔽，取全词表 top-8
  - 统计：真字是否出现在 top-k
  - 对比：bert-base-chinese vs 领域微调后
"""
import os, sys, json, time, random
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
BERT = os.path.join(BASE, "models", "bert")


def main():
    random.seed(0)
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(BERT)
    # model.safetensors 下载不完整（349MB vs 应有 412MB），改用完整的 pytorch_model.bin
    model = AutoModelForMaskedLM.from_pretrained(BERT, use_safetensors=False)
    model.eval()
    print("模型加载 OK, vocab", tok.vocab_size)

    # 取《再生缘》干净文本
    t = open(r"D:\文稿夹\新书\再生缘-陈端生.txt", encoding="utf-8").read()
    i = t.find("第一回"); i = t.find("第一回", i + 10)
    body = t[i:]
    sents = [s for s in body.replace("\n", "").split("。") if 12 <= len(s) <= 24][:60]
    print("测试句", len(sents))

    hits = {1: 0, 3: 0, 5: 0, 8: 0, 20: 0}
    total = 0
    t0 = time.time()
    for s in sents[:30]:
        for pos in range(1, len(s) - 1):
            ch = s[pos]
            if not ("\u4e00" <= ch <= "\u9fff"):
                continue
            masked = s[:pos] + "[MASK]" + s[pos + 1:]
            enc = tok(masked, return_tensors="pt")
            with torch.no_grad():
                logits = model(**enc).logits[0, pos]
            ids = torch.argsort(logits, descending=True)[:20].tolist()
            toks = [tok.convert_ids_to_tokens(i_) for i_ in ids]
            total += 1
            for k in hits:
                if ch in toks[:k]:
                    hits[k] += 1
            if total <= 12:
                print(f"   '{s[:12]}' 遮蔽 '{ch}' -> top5 {toks[:5]}")
    print(f"\n共测 {total} 个字，耗时 {time.time()-t0:.1f}s")
    for k in sorted(hits):
        print(f"   真字在 top-{k:2d}: {hits[k]}/{total} = {hits[k]/total*100:.1f}%")


if __name__ == "__main__":
    main()
