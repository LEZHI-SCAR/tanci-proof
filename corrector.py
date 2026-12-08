"""纠错引擎 v2：多重证据联合判定（保守）

证据源：
  E1. BERT MLM 的原字概率 p_orig 与候选概率 p_best
  E2. 领域语料（弹词《再生缘》+ 红楼梦）字频/词频
  E3. 全书自身（《筆生花》）字频/bigram —— 最贴近本 book's 分布
  E4. 形近候选（Unihan 四角码/笔画/部首/同音）
  E5. 异体字规范化（Unihan kSemanticVariant）

判定：只有在多项证据一致指向同一候选时才替换。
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
_v2i = None
_feed_names = None


def _load():
    global _session, _tok, _inv, _v2i, _feed_names
    if _session is None:
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, (os.cpu_count() or 4) - 1)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _session = ort.InferenceSession(os.path.join(MDIR, "model.onnx"),
                                        sess_options=so, providers=["CPUExecutionProvider"])
        _tok = Tokenizer.from_file(os.path.join(MDIR, "tokenizer.json"))
        _inv = {v: k for k, v in _tok.get_vocab().items()}
        _v2i = {v: k for k, v in _inv.items()}
        _feed_names = [i.name for i in _session.get_inputs()]
    return _session, _tok, _inv


MASK = "[MASK]"


def predict_batch(masked_texts, topk=12, B=16):
    sess, tok, inv = _load()
    res = []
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
        if "token_type_ids" in _feed_names:
            feed["token_type_ids"] = tt
        out = sess.run(None, feed)[0]
        for i, e in enumerate(encs):
            mpos = [j for j, t in enumerate(e.tokens) if t == MASK]
            if not mpos:
                res.append(([], np.zeros(0)))
                continue
            lg = out[i, mpos[0]].astype(np.float64)
            lg -= lg.max()
            p = np.exp(lg); p /= p.sum()
            idx = np.argpartition(-p, topk)[:topk]
            idx = idx[np.argsort(-p[idx])]
            lst = []
            for k in idx:
                ch = inv.get(int(k))
                if ch and not ch.startswith("##") and ch not in ("[UNK]", "[CLS]", "[SEP]", "[PAD]"):
                    lst.append((ch, float(p[k])))
            res.append((lst, p))
    return res


class CorrectorV2:
    def __init__(self, model_file="model.onnx", use_prefilter=True,
                 rare_freq=6, minp=0.02, ratio=3.0, maxp_orig=0.002):
        _load()
        self.use_prefilter = use_prefilter
        self.rare_freq = rare_freq
        self.minp = minp
        self.ratio = ratio
        self.maxp_orig = maxp_orig
        J = lambda f: json.load(open(os.path.join(BASE, f), encoding="utf-8"))
        self.book_cf = J("book_cf.json")          # 全书字频（简体空间）
        self.book_bg = J("book_bg.json")          # 全书 bigram
        self.dom_cf = J("char_freq.json")         # 领域语料字频
        self.dom_bg = J("bg_freq.json")           # 领域语料 bigram
        self.tanci_wc = J("tanci_wc.json")        # 弹词词表
        self.cand = J("cand_wide.json")           # 形近候选
        self.variant = J("variant_map.json")      # 异体字
        self.variant_rev = {}
        for a, b in self.variant.items():
            self.variant_rev.setdefault(b, a)

    # ---------- 预筛 ----------
    def suspicious(self, text):
        out = []
        n = len(text)
        for i, ch in enumerate(text):
            bf = self.book_cf.get(ch, 0)
            rare = bf < self.rare_freq
            l2 = text[i-1] if i >= 1 else ""
            r2 = text[i+1] if i+1 < n else ""
            bi_seen = ((l2 + ch) in self.book_bg) or ((ch + r2) in self.book_bg)
            if rare or not bi_seen:
                out.append(i)
        return out

    # ---------- 证据打分 ----------
    def cand_score(self, text, i, ch):
        """给候选字打分：域内可用性 + 词级一致性。"""
        n = len(text)
        l2 = text[i-1] if i >= 1 else ""
        r2 = text[i+1] if i+1 < n else ""
        score = 0.0
        # 1) 字在领域语料/全书中的频次（对数）
        f_book = self.book_cf.get(ch, 0)
        f_dom = self.dom_cf.get(ch, 0)
        if f_book > 0:
            score += 1.2
        if f_dom > 0:
            score += 0.8
        if f_book == 0 and f_dom == 0:
            score -= 1.5          # 域外字，几乎不可能是正解
        # 2) bigram 组合在域内出现
        if (l2 + ch) in self.dom_bg:
            score += 0.9
        if (ch + r2) in self.dom_bg:
            score += 0.9
        if (l2 + ch) in self.book_bg:
            score += 1.1
        if (ch + r2) in self.book_bg:
            score += 1.1
        # 3) 构成弹词词表中的词
        for a, b in ((i-1, i+2), (i, i+2), (i-2, i+1), (i-1, i+3), (i-2, i+2)):
            if a >= 0 and b <= n:
                w = text[a:b]
                if w in self.tanci_wc:
                    score += 1.0 * min(3, self.tanci_wc[w] / 5.0)
        return score

    def correct_line(self, text, debug=False, collect=None):
        if len(text) < 2:
            return text, []
        positions = list(range(len(text))) if not self.use_prefilter else self.suspicious(text)
        if not positions:
            return text, []
        masked = ["".join(text[:i]) + MASK + "".join(text[i+1:]) for i in positions]
        preds = predict_batch(masked)
        sess, tok, inv = _load()
        chars = list(text)
        changes = []
        for pos, (lst, pvec) in zip(positions, preds):
            if not lst:
                continue
            orig = chars[pos]
            oi = _v2i.get(orig)
            p_orig = float(pvec[oi]) if oi is not None else 0.0
            # 找出通过领域证据的候选
            cands = []
            for ch, p in lst[:8]:
                if ch == orig:
                    continue
                sc = self.cand_score(text, pos, ch)
                if sc > 0:
                    cands.append((ch, p, sc))
            if not cands:
                continue
            cands.sort(key=lambda x: -(x[1] + 0.10 * x[2]))
            best_ch, best_p, best_sc = cands[0]
            # 原字证据
            orig_sc = self.cand_score(text, pos, orig)
            if p_orig <= self.maxp_orig and best_p >= self.minp \
               and best_p >= p_orig * self.ratio and best_sc > orig_sc:
                changes.append((pos, orig, best_ch, round(p_orig, 6), round(best_p, 4), round(best_sc, 2)))
                chars[pos] = best_ch
                if debug:
                    print(f"    pos{pos} {orig}->{best_ch}  p {p_orig:.6f}->{best_p:.4f}  ev {orig_sc:.2f}->{best_sc:.2f}")
        return "".join(chars), changes


if __name__ == "__main__":
    c = CorrectorV2()
    tests = [
        "这文家其人年少即登瀛连三元点翰林",
        "不知他楚家所蓄甚心机",
        "双亲焦躁发威",
        "步小姐一向传闻美更贤",
        "深闺静处乐陶然又值三春景物妍花氯八侵藏",
        "当下这兄弟低头方耳语倒使那双亲焦躁发威",
        "真冒失我荒唐且问你怎得同家见父娘公子",
    ]
    t0 = time.time()
    for t in tests:
        out, ch = c.correct_line(t, debug=True)
        print("原文:", t)
        print("纠错:", out)
        print("---")
    print("耗时 %.1fs" % (time.time() - t0))
