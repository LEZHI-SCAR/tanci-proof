# -*- coding: utf-8 -*-
"""批量化的 BERT 标点推理（与逐窗推理数值等价，但快数倍）。

为什么需要
----------
原来的 `bert_infer._char_probs` 与 `pseudo_label.infer_probs` 都是
**逐窗口 batch=1** 前向：256 token 的窗口一次一个，
在 CPU 上 BLAS 吃不满，实测 1251.9 万字要跑 2 小时 38 分。
把窗口攒成 batch 之后，同一次 GEMM 处理多行，吞吐提升明显。

等价性
------
* 滑窗参数完全一致：max_len=256、stride=224（overlap 32）
* 填充用右侧 padding + attention_mask=0
  BERT/RoBERTa 的 position_ids 默认按 arange(seq_len) 生成，
  右侧填充**不会移动**真实 token 的位置编码，
  且 attention_mask 把填充位屏蔽掉 —— 因此真实 token 的输出与
  逐窗推理**逐位相同**（verify_fast.py 做数值比对，见下）

用法
----
    from bert_fast import char_probs_batched
    probs = char_probs_batched(model, tokenizer, chars, max_len=256,
                                stride=224, batch=16)
"""
import config_paths as _cfg
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

BASE = _cfg.BASE
sys.path.insert(0, BASE)
from train_punct_bert import encode_batch, NL


def _windows(n, max_len, stride):
    """与原实现同构的滑窗切分，返回 [(s, e), ...]。"""
    out = []
    s = 0
    while s < n:
        e = min(n, s + max_len)
        if e - s < 4:
            break
        out.append((s, e))
        if e >= n:
            break
        s += stride
    return out


class CharTokenizer:
    """逐字 subword 切分**带缓存**。

    `tokenizer.tokenize(ch)` 是逐字 Python 调用，在 256 字窗口的循环里
    成为真正的瓶颈（比 GEMM 还慢）。中文语料的字符重复率极高
    （词表仅 7941 个汉字），缓存命中率接近 100%。

    缓存后的切分结果与原实现**完全一致**（同一 tokenize 结果的缓存）。
    """

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.cache = {}
        self.cls = tokenizer.cls_token_id
        self.sep = tokenizer.sep_token_id
        self.unk = tokenizer.unk_token_id

    def ids_of(self, ch):
        v = self.cache.get(ch)
        if v is None:
            t = self.tok.tokenize(ch)
            v = self.tok.convert_tokens_to_ids(t) if t else ()
            self.cache[ch] = v
        return v

    def encode(self, chars, max_len):
        """与 train_punct_bert.encode_batch 同构（标签全省略，只取 head_pos）。

        返回 (ids, head_pos)。
        """
        input_ids = [self.cls]
        head_pos = []
        truncated = False
        for ch in chars:
            if len(input_ids) >= max_len - 1:
                truncated = True
                break
            if ch == "\n":
                input_ids.append(self.unk)
                head_pos.append(len(input_ids) - 1)
                continue
            ids = self.ids_of(ch)
            if not ids:
                continue
            head_pos.append(len(input_ids))
            for tid in ids:
                if len(input_ids) >= max_len - 1:
                    truncated = True
                    break
                input_ids.append(int(tid))
            if truncated:
                break
        input_ids.append(self.sep)
        input_ids = input_ids[:max_len]
        return input_ids, head_pos


@torch.no_grad()
def char_probs_batched(model, tokenizer, chars, max_len=256, stride=224,
                        batch=16, labs=None, tk=None):
    """返回 (probs[N, NL], valid[N])。

    与 `pseudo_label.infer_probs` / `bert_infer._char_probs` 输出等价。
    tk 可传入复用的 CharTokenizer 缓存（多次调用时提速明显）。
    """
    n = len(chars)
    probs = np.zeros((n, NL), dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    if n == 0:
        return probs, valid
    if labs is None:
        labs = [0] * n
    if tk is None:
        tk = CharTokenizer(tokenizer)

    wins = _windows(n, max_len, stride)
    for b0 in range(0, len(wins), batch):
        chunk = wins[b0:b0 + batch]
        enc = []
        for (s, e) in chunk:
            ids, head_pos = tk.encode(chars[s:e], max_len)
            enc.append((s, e, ids, head_pos))
        L = max(len(z[2]) for z in enc)
        ids_t = torch.zeros(len(enc), L, dtype=torch.long)
        attn_t = torch.zeros(len(enc), L, dtype=torch.long)
        for r, (_s, _e, ids, _hp) in enumerate(enc):
            ids_t[r, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            attn_t[r, :len(ids)] = 1
        lt, _lb = model(ids_t, attn_t)
        pt = F.softmax(lt, dim=-1).numpy()          # (B, L, NL)
        for r, (s, e, _ids, head_pos) in enumerate(enc):
            for ci, hp in enumerate(head_pos):
                if s + ci >= n:
                    break
                probs[s + ci] = pt[r, hp]
                valid[s + ci] = True
    return probs, valid


def verify_fast(model, tokenizer, chars, max_len=256, stride=224, batch=16):
    """数值比对：批量 vs 逐窗，返回最大绝对误差。"""
    from pseudo_label import infer_probs
    p1, v1 = infer_probs(model, tokenizer, chars, max_len=max_len, stride=stride)
    p2, v2 = char_probs_batched(model, tokenizer, chars, max_len=max_len,
                                 stride=stride, batch=batch)
    assert v1.shape == v2.shape
    same_valid = bool((v1 == v2).all())
    d = float(np.abs(p1 - p2).max())
    return {"max_abs_err": d, "same_valid": same_valid,
            "n": len(chars)}
