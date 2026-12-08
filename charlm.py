"""字符级语言模型：归一化对数概率 + 双向上下文。

模型：3-gram（左右各2字为上下文），用插值平滑（interpolated Kneser-Ney 简化版）
评分：score(ch | ctx2, ctx1) 与 score(ctx1 | ch, ctx2) 的对数概率
"""
import json, math, os
from collections import Counter, defaultdict

BASE = r"D:\Program Files\WorkBuddy\bshtmp"


class CharLM:
    def __init__(self, ngram_path=None, freq_path=None, order=3, smooth=0.15):
        self.order = order
        self.smooth = smooth
        ng = json.load(open(ngram_path or os.path.join(BASE, "ngram3.json"), encoding="utf-8"))
        self.ng = Counter(ng)
        self.cf = Counter(json.load(open(freq_path or os.path.join(BASE, "char_freq.json"), encoding="utf-8")))
        self.total = sum(self.cf.values()) or 1
        # bigram 计数（用于归一化分母）
        self.bg = Counter()
        for g, c in self.ng.items():
            self.bg[g[:order-1]] += c
        self.vocab = set(self.cf)
        self.loguni = {ch: math.log(max(1, n) / self.total) for ch, n in self.cf.items()}
        self._loguni_default = math.log(1.0 / self.total)
        self._cache = {}

    def p(self, ctx, ch):
        """P(ch | ctx)，ctx 长度 order-1 的字符串（按左到右）"""
        g = ctx + ch
        c3 = self.ng.get(g, 0)
        c2 = self.bg.get(ctx, 0)
        c1 = self.cf.get(ch, 0)
        if c2 > 0:
            p3 = c3 / c2
        else:
            p3 = 0.0
        # 退化到 bigram
        if len(ctx) >= 2:
            p2 = self.ng.get(ctx[-1] + ch, 0) / max(1, self.bg.get(ctx[-1], 0))
        else:
            p2 = 0.0
        p1 = c1 / self.total
        lam = self.smooth
        lam2 = self.smooth * 0.5
        p = lam * p3 + lam2 * p2 + (1 - lam - lam2) * p1
        if p <= 0:
            p = 1e-12
        return math.log(p)

    def logp_uni(self, ch):
        return self.loguni.get(ch, self._loguni_default)

    def score_ctx(self, ctx2, ctx1, ch, nxt1, nxt2):
        """双向上下文联合对数概率"""
        s = 0.0
        s += self.p(ctx2 + ctx1, ch)        # 左 -> 当前
        if nxt1:
            s += self.p((ctx1 + ch)[-(self.order-1):], nxt1)
        if nxt2 and nxt1:
            s += self.p((ch + nxt1)[-(self.order-1):], nxt2)
        return s

    def in_vocab(self, ch):
        return ch in self.vocab


if __name__ == "__main__":
    lm = CharLM()
    print("vocab:", len(lm.vocab), "total:", lm.total)
    # 验证：正常句子 vs 噪声
    for t in ["这文家其人年少即登瀛", "不知他楚家所蓄甚心机", "花香入帘", "深闺静处乐陶然"]:
        print()
        print("句:", t)
        s = 0.0
        for i, ch in enumerate(t):
            c2 = t[i-2] if i >= 2 else ""
            c1 = t[i-1] if i >= 1 else ""
            n1 = t[i+1] if i+1 < len(t) else ""
            n2 = t[i+2] if i+2 < len(t) else ""
            sc = lm.score_ctx(c2, c1, ch, n1, n2)
            s += sc
            print(f"   {ch} {sc:8.2f}")
        print("  句总分:", round(s, 2))
