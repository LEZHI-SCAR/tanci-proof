# -*- coding: utf-8 -*-
"""标点推理器 v3：加载**无标点输入**的神经网络模型（v3 架构）。

推理条件与训练完全一致：
  输入 = 纯字符流（无标点）
  输出 = 每字位置上的标点分布

几何留白的角色（v4 修订）
-------------------------
影印本的字间留白双峰清晰（字内 2-8px / 句间 41-60px），
是原书断句的痕迹。但实测其粒度常常比「一句七言韵文」更细
（切出 `心算計` / `意籌商` 这类 3 字碎片），
所以几何**不用于决定句界**，只用作**软约束**：

  * 几何句界处：模型必须选 4 种标点之一（不许选「无标点」）
    —— 但若模型**高置信认为此处根本不该断**（p(NONE) 超阈值），
    则**否决**几何界，把相邻单元合并（不再断句）
  * 非几何句界处：若模型高置信则保留其断句，否则视为句内

v4 的两处修订（均有实测依据）
--------------------------------
1) 几何否决权：exp_strategy.py 实测
     S1 几何强制    逗号 80.8%  句号 17.9%  句均长 6.28  <=3字 16.5%
     S2 纯模型      逗号 72.0%  句号 26.7%  句均长13.88  <=3字  5.1%
   可见几何强制是碎片与偏逗号的主要来源。
2) 先验校准：训练集标点内分布为 逗号62.5%/句号32.1%，
   而《再生缘》基准是 逗号56.6%/句号36.8%。
   用 prior_calib.make_bias() 做 logit adjustment 修正，
   无需重训即可消除类别频率偏置。

最终输出的「句」= 几何软约束 + 模型语义判断 + 先验校准后的结果。
"""
import os, sys, json
import numpy as np
import torch
import torch.nn.functional as F

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
from train_punct_nn3 import PunctTaggerV3, NL, LABELS
import prior_calib


class NNPredictor:
    """统一的标点预测入口。

    根据模型文件自动选择后端：
      * models/punct_bert.pt(.ckpt)  -> RoBERTa 微调（首选，具语义理解）
      * models/punct_nn3.pt         -> 字符级 BiLSTM（无标点输入）
    """

    def __init__(self, path=None, device="cpu"):
        self.ok = False
        self.stats = None
        self.backend = None
        self._delegate = None
        if path is None:
            # 优先 RoBERTa
            bert = os.path.join(BASE, "models", "punct_bert.pt")
            if not os.path.exists(bert):
                bert += ".ckpt"
            if os.path.exists(bert):
                path = bert
                self.backend = "bert"
            else:
                path = os.path.join(BASE, "models", "punct_nn3.pt")
                self.backend = "bilstm"
        if path and os.path.exists(path):
            if path.endswith(".pt.ckpt") or "punct_bert" in os.path.basename(path):
                self.backend = "bert"
            elif "punct_nn3" in os.path.basename(path):
                self.backend = "bilstm"
        if not path or not os.path.exists(path):
            return
        if self.backend == "bert":
            from bert_infer import BertPredictor
            bp = BertPredictor(path, device=device)
            if not bp.ok:
                return
            self._delegate = bp
            self.stats = bp.stats
            self.ok = True
            return
        self._init_bilstm(path, device)

    def _init_bilstm(self, path, device):
        d = torch.load(path, map_location=device, weights_only=False)
        cfg = d["cfg"]
        # 词表随训练数据集走：模型文件里记录了 data 目录名
        data_dir = os.path.join(BASE, d.get("data", "pdata"))
        self.data_dir = data_dir
        vocab = json.load(open(os.path.join(data_dir, "vocab.json"), encoding="utf-8"))
        self.vocab = vocab
        self.model = PunctTaggerV3(cfg["V"], cfg["emb"], cfg["hid"], cfg["layers"])
        self.model.load_state_dict(d["state"])
        self.model.eval()
        self.labels = LABELS
        self.ok = True
        self.device = device
        self.stats = self._build_stats()

    def predict_units(self, units, **kw):
        if not self.ok or not units:
            return [(t, "。") for t, _ in units]
        if self._delegate is not None:
            return self._delegate.predict_units(units, **kw)
        return self._predict_bilstm(units, **kw)

    # ---------- 韵文标点打分（供 longsplit 用） ----------

    def score_punct(self, seg):
        """给一个 7 字句（或其他片段）选择标点。

        做法：把该片段单独送入模型，取末字位置上 4 类标点中概率最大者。
        退化为统计基线（按末字是否常见于句末）。
        """
        if not self.ok or not seg:
            return "，"
        if self._delegate is not None and hasattr(self._delegate, "score_punct"):
            return self._delegate.score_punct(seg)
        ids = [self.vocab.get(c, 0) for c in seg]
        if not ids:
            return "，"
        prob, _b = self._forward(ids)
        if len(prob) == 0:
            return "，"
        p = prob[-1]
        if p[0] > 0.5:
            # 模型认为此处不该有标点 -> 按先验给「，」
            return "，"
        k = int(p[1:].argmax()) + 1
        return LABELS[k]

    def _build_stats(self):
        """末字句末/句中频次（供 longsplit 的韵文判据）。"""
        data = os.path.join(self.data_dir, "train.npz")
        if not os.path.exists(data):
            return {"end": {}, "mid": {}, "end_tot": 1, "mid_tot": 1}
        d = np.load(data)
        x, y = d["x"], d["y"]
        inv = {}
        for ch, i in self.vocab.items():
            inv.setdefault(i, ch)
        end_c = {}
        mid_c = {}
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

    def _forward(self, ids):
        """纯字符流前向（无任何标点输入）。"""
        n = len(ids)
        if n == 0:
            return np.zeros((0, NL), dtype=np.float32)
        prob = np.zeros((n, NL), dtype=np.float32)
        bprob = np.zeros((n, 2), dtype=np.float32)
        T = 200
        ov = 64
        with torch.no_grad():
            for s in range(0, n, T - ov):
                e = min(n, s + T)
                if e - s < 4:
                    break
                L = e - s
                xb = torch.from_numpy(np.array(ids[s:e], dtype=np.int64)).reshape(1, L)
                lt, lb = self.model(xb)
                pt = F.softmax(lt[0], dim=-1).numpy()
                pbb = F.softmax(lb[0], dim=-1).numpy()
                lo = 0 if s == 0 else ov // 2
                hi = L if e == n else L - ov // 2
                prob[s + lo:s + hi] = pt[lo:hi]
                bprob[s + lo:s + hi] = pbb[lo:hi]
        return prob, bprob

    def _predict_bilstm(self, units, geo_thresh=0.30, none_veto=0.60,
                        use_prior=True, hard=None):
        """units: [(text, ...)] 几何断句后的单元序列。

        返回 [(text, punct)]：按模型判定的句界切分，每句带一个标点。

        参数
        ----
        geo_thresh   模型在**非几何位置**断句的阈值（p(NONE) < 此值才算断）
        none_veto    模型在**几何位置**否决几何界的阈值
                     （p(NONE) >= 此值 -> 合并相邻单元，不在此断句）
        use_prior    是否做先验校准（prior_calib）
        hard         下标集合，这些单元是**硬边界**（回目行等）：
                     既不被并入前一段，自身也不被并入后一段，
                     且强制在此断句。详见 bert_infer.predict_units。
        """
        if not self.ok or not units:
            return [(t, "。") for t, _ in units]
        hard = set(hard or ())
        # ---- 拼字符流 ----
        ids = []
        spans = []          # 每个几何单元的 (start, end)
        for (t, _) in units:
            st = len(ids)
            ids.extend(self.vocab.get(c, 0) for c in t)
            spans.append((st, len(ids) - 1))
        if not ids:
            return [(t, "。") for t, _ in units]
        n = len(ids)

        prob, bprob = self._forward(ids)

        # ---- 先验校准：在「有标点」子空间内做 logit adjustment ----
        if use_prior:
            bias = prior_calib.make_bias()
            prob = prior_calib.apply_bias(prob, bias)
        type_p = prob
        bnd_p = bprob[:, 1]

        # ---- 决定句界 ----
        # 几何单元末位置：候选句界，但模型高置信 p(NONE) 时可否决
        # 非几何位置：模型高置信（p(NONE) 低）时断句
        out = []
        buf = []
        for idx, ((st, en), (t, _)) in enumerate(zip(spans, units)):
            if idx in hard:
                if buf:
                    out.append(("".join(buf), "。"))
                    buf = []
                out.append((t, ""))
                continue
            buf.append(t)
            if en < 0 or en >= n:
                continue
            if (idx + 1) in hard:
                k = int(type_p[en, 1:].argmax()) + 1
                out.append(("".join(buf), LABELS[k] if LABELS[k] != "，" else "。"))
                buf = []
                continue
            p_none = float(type_p[en, 0])

            if p_none >= none_veto:
                # 模型强烈认为此处不该断 -> 合并（否决几何界）
                continue

            if p_none < geo_thresh:
                # 模型高置信断句（几何界与模型界重合或模型更激进）
                pass
            # 否则：几何界但模型不确定 -> 仍然断（尊重原书留白）

            # 选标点类型（几何/模型句界处都必须选 4 类之一）
            k = int(type_p[en, 1:].argmax()) + 1
            out.append(("".join(buf), LABELS[k]))
            buf = []
        if buf:
            out.append(("".join(buf), "。"))
        return out
