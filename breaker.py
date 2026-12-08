"""断句与标点重建引擎 v3 —— 经典最小代价切分。

段代价 = 段内各位置的接合力代价之和 + 该段末的标点代价 + 长度惩罚
这样"接合力弱"的位置自然成为段界，无需手工调权重。
"""
import os, re, json, math
from collections import Counter

BASE = r"D:\Program Files\WorkBuddy\bshtmp"


class Breaker:
    def __init__(self, lm=None, maxlen=40, minlen=5, ideal=22, seg_cost=9.0):
        from domain_lm import DomainLM
        self.lm = lm or DomainLM()
        st = json.load(open(os.path.join(BASE, "punct_stats.json"), encoding="utf-8"))
        self.comma1 = Counter(st["comma1"])
        self.stop1 = Counter(st["stop1"])
        self.start1 = Counter(st["start1"])
        self.tot = sum(self.comma1.values()) or 1
        self.maxlen = maxlen
        self.minlen = minlen
        self.ideal = ideal
        self.seg_cost = seg_cost
        self.END_CHARS = set("了呀啊呢吧么之乎者也矣耳耶嘛啦哉兮着")
        self.NO_START = set("的了着過地在与和把被就都很也不之其所而及")
        self.Q_END = set("么呢吗耶")
        self._jc = {}

    def joincost(self, s, i):
        """位置 i 处"不断开"的代价 = -log P(s[i] | s[i-2], s[i-1])。"""
        if i in self._jc:
            return self._jc[i]
        n = len(s)
        l2 = s[i-2] if i >= 2 else ""
        l1 = s[i-1]
        v = -self.lm.logp(l2, l1, s[i])
        self._jc[i] = v
        return v

    def punctcost(self, s, pos, is_end):
        """段末标点代价：越可能是标点处，越低。"""
        if is_end:
            base = 0.0
        else:
            base = 6.0
        l1 = s[pos-1]
        r1 = s[pos] if pos < len(s) else ""
        # 前字常跟逗号 -> 边界更可能
        p = (self.comma1.get(l1, 0) + 1.0) / (self.tot + 2000.0)
        base -= 10.0 * math.log(p / 0.02)
        if l1 in self.END_CHARS:
            base -= 2.0
        if r1 and self.start1.get(r1, 0) > 40:
            base -= 1.0
        if r1 and r1 in self.NO_START:
            base += 2.0
        return base

    def segment(self, s):
        n = len(s)
        if n <= self.maxlen:
            return [(0, n, "。")]
        INF = float("inf")
        best = [INF] * (n + 1)
        back = [0] * (n + 1)
        best[0] = 0.0
        for j in range(self.minlen, n + 1):
            lo = max(0, j - self.maxlen)
            hi = j - self.minlen
            for i in range(lo, hi + 1):
                if best[i] == INF:
                    continue
                # 段内接合力代价（i..j 之间的位置 i+1..j-1）
                seg = 0.0
                for k in range(i + 1, j):
                    seg += self.joincost(s, k)
                c = best[i] + seg
                c += self.punctcost(s, j, j == n)
                L = j - i
                # 长度惩罚：以理想段长为中心，偏离越大越贵
                c += 0.55 * abs(L - self.ideal)
                if L < self.minlen + 2:
                    c += 3.0
                if L > self.maxlen - 4:
                    c += 3.0
                # 每段固定成本：强迫在强信号处切分
                c += self.seg_cost
                if c < best[j]:
                    best[j] = c
                    back[j] = i
        if best[n] == INF:
            return [(0, n, "。")]
        cuts = []
        j = n
        while j > 0:
            i = back[j]
            cuts.append((i, j))
            j = i
        cuts.reverse()
        out = []
        for idx, (a, b) in enumerate(cuts):
            out.append((a, b, self.pick_punct(s, b, idx == len(cuts) - 1)))
        return out

    def pick_punct(self, s, pos, is_last):
        if is_last:
            return "。"
        l1 = s[pos-1]; r1 = s[pos]
        if l1 in self.Q_END and r1 in "，。":
            return "？"
        if l1 in self.END_CHARS and self.start1.get(r1, 0) > 100:
            return "。"
        return "，"


if __name__ == "__main__":
    bk = Breaker()
    tests = [
        "深闺静处乐陶然又值三春景物妍花氯八侵藏话说大明正德之年有一段希奇故事妙新文来缺苔痕分影照清壹永惠风暄最好光险",
        "当下这兄弟低头方耳语倒使那双亲焦躁发威真冒失我荒唐且问你怎得同家见父娘公子当时喆问慌忙启口告端群爹母呀孩儿",
    ]
    for t in tests:
        print("原文:", t)
        for a, b, p in bk.segment(t):
            print(f"   [{p}] {t[a:b]}")
        print("---")
