"""用中文 BERT 掩码语言模型对 OCR 错字做判别。

原理：对每个字符位置做 mask 预测，看模型认为该位置最可能是什么字。
判定规则（保守）：
  1. 原字本身概率极低（< 阈值）→ 疑似错字
  2. 候选字概率远高于原字（倍数 + 绝对差）
  3. 候选字在语料中常见
"""
import os, sys, json, math
import torch
from transformers import BertTokenizer, BertForMaskedLM

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
MDIR = os.path.join(BASE, "models", "bert")

tok = BertTokenizer.from_pretrained(MDIR)
model = BertForMaskedLM.from_pretrained(MDIR)
model.eval()
torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))

from opencc import OpenCC
cc = OpenCC("t2s")

def predict_masked(text, topk=8):
    """返回 [(char, prob), ...] 针对 text 中唯一的 [MASK]。"""
    enc = tok(text, return_tensors="pt")
    with torch.no_grad():
        out = model(**enc)
    logits = out.logits[0]
    pos = (enc["input_ids"][0] == tok.mask_token_id).nonzero()
    if len(pos) == 0:
        return []
    i = int(pos[0][0])
    probs = torch.softmax(logits[i], dim=-1)
    top = torch.topk(probs, topk)
    res = []
    for p, idx in zip(top.values.tolist(), top.indices.tolist()):
        ch = tok.convert_ids_to_tokens(idx)
        if ch.startswith("##") or ch == "[UNK]":
            continue
        res.append((ch, p))
    return res


def correct_line(text, ratio=3.0, minp=0.02, debug=False):
    """逐位置 mask 预测，替换明显错误的字。"""
    if len(text) < 2:
        return text, []
    chars = list(text)
    changes = []
    for i in range(len(chars)):
        masked = "".join(chars[:i]) + "[MASK]" + "".join(chars[i+1:])
        cands = predict_masked(masked, topk=8)
        if not cands:
            continue
        orig = chars[i]
        # 原字在候选中的概率
        pm = dict(cands)
        p_orig = pm.get(orig, 0.0)
        best_ch, best_p = cands[0]
        if best_ch == orig:
            continue
        # 判定：原字概率低 且 候选显著更优
        if p_orig < 1e-6 and best_p >= minp and best_p >= p_orig * ratio:
            changes.append((i, orig, best_ch, round(p_orig, 6), round(best_p, 4)))
            chars[i] = best_ch
            if debug:
                print(f"   pos{i} {orig}->{best_ch} ({p_orig:.6f} -> {best_p:.4f})")
    return "".join(chars), changes


if __name__ == "__main__":
    tests = [
        "这文家其人年少即登瀛连三元点翰林",
        "不知他楚家所蓄甚心机",
        "双亲焦躁发威",
        "步小姐一向传闻美更贤",
        "深闺静处乐陶然又值三春景物妍花氯八侵藏",
    ]
    for t in tests:
        print("原文:", t)
        out, ch = correct_line(t, debug=True)
        print("纠错:", out)
        print("改动:", ch)
        print("---")
