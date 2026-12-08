"""ONNX Runtime 版中文 MLM 错字判别与纠错（优化版）。

要点：
  1. 计算【全词表】概率，取原字的真实概率 p_orig（而非仅在 top-k 中查找）
  2. 预筛：只对"可疑位置"做 mask 推理，大幅提速
     可疑判定 = 该字在干净语料中低频  或  其左右 bigram 在语料中未见
  3. 保守替换：仅当 p_orig 极低 且 argmax 概率显著更高 时才改
"""
import os, json, math, time
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
MDIR = os.path.join(BASE, "models", "bert_onnx")

_session = None
_tok = None
_inv = None


def _load(model_file="model.onnx"):
    global _session, _tok, _inv
    if _session is None:
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, (os.cpu_count() or 4) - 1)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _session = ort.InferenceSession(os.path.join(MDIR, model_file),
                                        sess_options=so,
                                        providers=["CPUExecutionProvider"])
        _tok = Tokenizer.from_file(os.path.join(MDIR, "tokenizer.json"))
        _inv = {v: k for k, v in _tok.get_vocab().items()}
    return _session, _tok, _inv


MASK = "[MASK]"
_feeds = None


def _feed_names():
    global _feeds
    if _feeds is None:
        sess = _load()[0]
        _feeds = [i.name for i in sess.get_inputs()]
    return _feeds


def predict_batch(masked_texts, topk=10):
    """对一批 masked 文本推理，返回 [(char, prob), ...] 列表（按概率降序）。
    同时附带原字概率需由调用方按 vocab 查（见 prob_of）。"""
    sess, tok, inv = _load()
    names = _feed_names()
    res = []
    B = 16
    for s in range(0, len(masked_texts), B):
        batch = masked_texts[s:s + B]
        encs = [tok.encode(t) for t in batch]
        maxlen = max(len(e.ids) for e in encs)
        ids = np.zeros((len(batch), maxlen), dtype=np.int64)
        tt = np.zeros((len(batch), maxlen), dtype=np.int64)
        am = np.zeros((len(batch), maxlen), dtype=np.int64)
        for i, e in enumerate(encs):
            n = len(e.ids)
            ids[i, :n] = e.ids
            tt[i, :n] = e.type_ids
            am[i, :n] = 1
        feed = {"input_ids": ids, "attention_mask": am}
        if "token_type_ids" in names:
            feed["token_type_ids"] = tt
        out = sess.run(None, feed)[0]
        for i, e in enumerate(encs):
            mpos = [j for j, t in enumerate(e.tokens) if t == MASK]
            if not mpos:
                res.append(([], np.zeros(0)))
                continue
            j = mpos[0]
            lg = out[i, j].astype(np.float64)
            lg -= lg.max()
            p = np.exp(lg)
            p /= p.sum()
            idx = np.argpartition(-p, topk)[:topk]
            idx = idx[np.argsort(-p[idx])]
            lst = []
            for k in idx:
                ch = inv.get(int(k))
                if ch and not ch.startswith("##") and ch not in ("[UNK]", "[CLS]", "[SEP]", "[PAD]"):
                    lst.append((ch, float(p[k])))
            res.append((lst, p))
    return res


class Corrector:
    def __init__(self, model_file="model.onnx", ratio=4.0, minp=0.05, maxp_orig=0.01,
                 use_prefilter=True, rare_freq=8):
        _load(model_file)
        self.ratio = ratio
        self.minp = minp
        self.maxp_orig = maxp_orig
        self.use_prefilter = use_prefilter
        self.rare_freq = rare_freq
        self.cf = json.load(open(os.path.join(BASE, "char_freq.json"), encoding="utf-8"))
        self.bg = json.load(open(os.path.join(BASE, "bg_freq.json"), encoding="utf-8")) \
            if os.path.exists(os.path.join(BASE, "bg_freq.json")) else {}
        self.vocab = set(self.cf)

    def suspicious(self, text):
        """返回可疑位置下标列表。"""
        n = len(text)
        out = []
        for i, ch in enumerate(text):
            f = self.cf.get(ch, 0)
            rare = f < self.rare_freq
            # 左右 bigram 是否在语料中见过
            l2 = text[i-1] if i >= 1 else ""
            r2 = text[i+1] if i+1 < n else ""
            unk_bi = False
            if self.bg:
                if (l2 + ch) not in self.bg and (ch + r2) not in self.bg:
                    unk_bi = True
            if rare or unk_bi:
                out.append(i)
        return out

    def correct_line(self, text, debug=False):
        if len(text) < 2:
            return text, []
        positions = list(range(len(text))) if not self.use_prefilter else self.suspicious(text)
        if not positions:
            return text, []
        masked = ["".join(text[:i]) + MASK + "".join(text[i+1:]) for i in positions]
        preds = predict_batch(masked)
        sess, tok, inv = _load()
        v2i = {v: k for k, v in inv.items()}
        chars = list(text)
        changes = []
        for pos, (lst, pvec) in zip(positions, preds):
            if not lst:
                continue
            orig = chars[pos]
            oi = v2i.get(orig)
            p_orig = float(pvec[oi]) if oi is not None else 0.0
            best_ch, best_p = lst[0]
            if best_ch == orig:
                continue
            if p_orig <= self.maxp_orig and best_p >= self.minp and best_p >= p_orig * self.ratio:
                changes.append((pos, orig, best_ch, round(p_orig, 6), round(best_p, 4)))
                chars[pos] = best_ch
                if debug:
                    print(f"    pos{pos} {orig}->{best_ch}  {p_orig:.6f} -> {best_p:.4f}")
        return "".join(chars), changes


if __name__ == "__main__":
    t0 = time.time()
    c = Corrector()
    tests = [
        "这文家其人年少即登瀛连三元点翰林",
        "不知他楚家所蓄甚心机",
        "双亲焦躁发威",
        "步小姐一向传闻美更贤",
        "深闺静处乐陶然又值三春景物妍花氯八侵藏",
    ]
    for t in tests:
        out, ch = c.correct_line(t, debug=True)
        print("原文:", t)
        print("纠错:", out)
        print("---")
    print("耗时 %.1fs" % (time.time() - t0))
