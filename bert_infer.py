# -*- coding: utf-8 -*-
"""RoBERTa 标点推理器：加载微调后的中文 RoBERTa 做标点恢复。

与 BiLSTM 版本的关键差异
------------------------
* 输入是 **subword 序列**（RoBERTa 的 WordPiece），需做标签对齐
* 输入中**不含任何标点**（与训练一致）
* 上下文窗口更大（512 vs 200），且具备预训练语义知识

推理流程
--------
1. 几何断句单元 -> 拼成纯字符流
2. 滑窗编码（max_len，重叠 32），每窗做一次前向
3. 取每个汉字**首 subword** 的输出作为该字的标点分布
4. 几何句界处强制在 4 种标点中选（利用原书断句痕迹）
5. 组装成 [(句文本, 标点)]
"""
import os, sys, json
import numpy as np
import torch
import torch.nn.functional as F

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
from train_punct_bert import encode_batch, CharEncoder, BERT_DIR, NL, LABELS
import prior_calib


class BertPredictor:
    def __init__(self, path=None, device="cpu", max_len=256, batch=8, fast=True,
                 bnd_thresh=0.60):
        self.ok = False
        self.max_len = max_len
        self.batch = batch
        self.fast = fast
        self.bnd_thresh = bnd_thresh
        self._tk = None
        p = path or os.path.join(BASE, "models", "punct_bert.pt")
        if not os.path.exists(p):
            p = p + ".ckpt"
        if not os.path.exists(p):
            return
        from transformers import AutoTokenizer
        from train_punct_bert import BertPunct
        self.tokenizer = AutoTokenizer.from_pretrained(BERT_DIR)
        ck = torch.load(p, map_location=device, weights_only=False)
        self.model = BertPunct(BERT_DIR)
        self.model.load_state_dict(ck["state"])
        self.model.eval()
        # 词表随训练数据集走：checkpoint 里记录了 data 目录名
        data_dir = ck.get("cfg", {}).get("data", "pdata")
        self.data_dir = os.path.join(BASE, data_dir)
        vocab = json.load(open(os.path.join(self.data_dir, "vocab.json"), encoding="utf-8"))
        self.vocab = vocab
        self.enc = CharEncoder(vocab)
        self.ok = True
        self.stats = self._build_stats()

    def _build_stats(self):
        data = os.path.join(self.data_dir, "train.npz")
        if not os.path.exists(data):
            return {"end": {}, "mid": {}, "end_tot": 1, "mid_tot": 1}
        d = np.load(data)
        x, y = d["x"], d["y"]
        inv = {}
        for ch, i in self.vocab.items():
            inv.setdefault(i, ch)
        end_c = {}; mid_c = {}
        for i in range(len(x)):
            ch = inv.get(int(x[i]), "")
            if not ch or ch == "\n":
                continue
            if y[i] > 0:
                end_c[ch] = end_c.get(ch, 0) + 1
            else:
                mid_c[ch] = mid_c.get(ch, 0) + 1
        return {"end": end_c, "mid": mid_c,
                "end_tot": sum(end_c.values()) or 1,
                "mid_tot": sum(mid_c.values()) or 1}

    def _char_probs_dual(self, chars):
        """返回 (type_probs[N,5], bnd_probs[N,2])。

        fast=True 走 bert_fast 的批量路径（逐字切分带缓存 + 窗口攒批），
        与历史逐窗实现在**同一滑窗约定**下（窗口 s+max_len，stride=max_len-32）
        数值等价，实测最大绝对误差 2.0e-6、argmax 一致率 1.000000，
        CPU 吞吐高约 1.2 倍。
        """
        from punct_decide import char_probs_dual
        if self._tk is None:
            from bert_fast import CharTokenizer
            self._tk = CharTokenizer(self.tokenizer)
        tp, bp, _valid = char_probs_dual(
            self.model, self.tokenizer, chars,
            max_len=self.max_len, stride=self.max_len - 32,
            batch=max(self.batch, 16), tk=self._tk)
        return tp, bp

    def _char_probs(self, chars):
        """返回每个字符的 (NL,) 标点概率（兼容旧调用方）。"""
        n = len(chars)
        probs = np.zeros((n, NL), dtype=np.float32)
        if n == 0:
            return probs
        labs = [0] * n
        stride = self.max_len - 32
        if self.fast:
            from bert_fast import char_probs_batched, CharTokenizer
            if self._tk is None:
                self._tk = CharTokenizer(self.tokenizer)
            probs, _valid = char_probs_batched(
                self.model, self.tokenizer, chars,
                max_len=self.max_len, stride=stride,
                batch=max(self.batch, 16), tk=self._tk)
            return probs
        with torch.no_grad():
            for s in range(0, n, stride):
                e = min(n, s + self.max_len)
                if e - s < 4:
                    break
                ids, _lab, head_pos = encode_batch(
                    self.tokenizer, chars[s:e], labs[s:e], self.max_len)
                ids_t = torch.tensor([ids], dtype=torch.long)
                attn_t = torch.ones(1, len(ids), dtype=torch.long)
                lt, _lb = self.model(ids_t, attn_t)
                pt = F.softmax(lt[0], dim=-1).numpy()
                for ci, hp in enumerate(head_pos):
                    if s + ci >= n:
                        break
                    probs[s + ci] = pt[hp]
        return probs

    def score_punct(self, seg):
        """给一个片段（通常是 7 字韵文句）选择标点。

        取末字位置上 4 类标点中概率最大者；若模型认为无需标点则按先验给「，」。
        """
        if not self.ok or not seg:
            return "，"
        chars = list(seg)
        probs = self._char_probs(chars)
        if len(probs) == 0:
            return "，"
        p = probs[-1]
        if p[0] > 0.5:
            return "，"
        k = int(p[1:].argmax()) + 1
        return LABELS[k]

    def predict_units(self, units, geo_thresh=0.30, none_veto=0.55,
                      use_prior=True, hard=None, bnd_thresh=None):
        """units: [(text, ...)] -> [(text, punct)]

        双头决策（2026-10-29 起）
        ------------------------
        旧版只用**类型头** argmax 决定「这里断不断」，但类型头训练时
        NONE 类权重被压到 0.25 ⇒ 系统性偏向预测标点 ⇒ 过度断句。
        实测 p9 在 evalB_98 上：类型头 P=0.670/R=0.981（均句 5.00 vs 金标 7.32），
        而边界头 p(bnd) 在 gold 句界处 0.95、非句界处 0.06（分离度近乎完美）。

        现在：
          * 句界位置  = 边界头 p(bnd=1) >= bnd_thresh
          * 标点类型  = 类型头在 4 类标点中的 argmax
        bnd_thresh=None 时用 `self.bnd_thresh`（构造时可指定）。

        hard
        ----
          下标集合，这些单元是**硬边界**：既不会被并入前一缓冲区，
          自身也不会被并入后一缓冲区，且强制在此断句。
          用于回目行「第X回」——模型对这些短串给出高 p(NONE)
          （训练语料里「第X回」几乎不带标点），若不保护会被
          并入前面的散文，导致回目行消失、回数从 32 掉到 23。
        """
        if not self.ok or not units:
            return [(t, "。") for t, _ in units]
        hard = set(hard or ())
        if bnd_thresh is None:
            bnd_thresh = self.bnd_thresh
        chars = []
        spans = []
        for (t, _) in units:
            st = len(chars)
            chars.extend(t)
            spans.append((st, len(chars) - 1))
        if not chars:
            return [(t, "。") for t, _ in units]
        n = len(chars)
        tp, bp = self._char_probs_dual(chars)

        if use_prior:
            bias = prior_calib.make_bias()
            tp = prior_calib.apply_bias(tp, bias)

        out = []
        buf = []
        for i, ((st, en), (t, _)) in enumerate(zip(spans, units)):
            if i in hard:
                # 硬边界单元：先把缓冲区结算，再单独成条
                if buf:
                    out.append(("".join(buf), "。"))
                    buf = []
                out.append((t, ""))
                continue
            buf.append(t)
            if en < 0 or en >= n:
                continue
            if (i + 1) in hard:
                # 下一个是硬边界 -> 本单元必须在此断开
                k = int(tp[en, 1:].argmax()) + 1 if tp[en, 1:].size else 1
                out.append(("".join(buf), LABELS[k] if LABELS[k] != "，" else "。"))
                buf = []
                continue
            # 边界头决定「这里断不断」
            if float(bp[en, 1]) < bnd_thresh:
                # 模型认为此处不该断 -> 合并
                continue
            k = int(tp[en, 1:].argmax()) + 1
            out.append(("".join(buf), LABELS[k]))
            buf = []
        if buf:
            out.append(("".join(buf), "。"))
        return out
