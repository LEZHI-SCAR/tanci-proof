"""弹词领域语言模型 + 断句标点重建。

领域 LM：仅用《再生缘》（清代弹词，65万字）训练字符 trigram，
外加《红楼梦》作通用补充。对每个候选断点计算"断 vs 不��"的似然比，
取最优切分（DP），插入符合中文规范的标点。

标点规范：
  句末：。  ？  ！
  句中：，  、  ：  ；  —
"""
import os, re, json, math
from collections import Counter, defaultdict

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
HAN = re.compile(r"[一-鿿]")


def train_domain_lm():
    """用《再生缘》+ 红楼梦训练字符 trigram LM（简体空间）。"""
    from opencc import OpenCC
    cc = OpenCC("t2s")
    texts = []
    p = r"D:\文稿夹\新书\再生缘-陈端生.txt"
    t = open(p, encoding="utf-8").read()
    i = t.find("第一回")
    i = t.find("第一回", i + 10)
    texts.append(t[i:])
    d = os.path.join(BASE, "corpus", "hlm2")
    for fn in sorted(os.listdir(d)):
        texts.append(open(os.path.join(d, fn), encoding="utf-8").read())

    tri = Counter()
    bi = Counter()
    uni = Counter()
    for t in texts:
        s = "".join(HAN.findall(cc.convert(t)))
        for ch in s:
            uni[ch] += 1
        for i2 in range(len(s) - 1):
            bi[s[i2:i2 + 2]] += 1
        for i2 in range(len(s) - 2):
            tri[s[i2:i2 + 3]] += 1
    return tri, bi, uni


class DomainLM:
    def __init__(self):
        self.tri, self.bi, self.uni = train_domain_lm()
        self.total = sum(self.uni.values())
        self.tot_bi = sum(self.bi.values())
        self.tot_tri = sum(self.tri.values())

    def logp(self, ctx2, ctx1, ch):
        """P(ch | ctx2, ctx1) 对数概率，插值平滑。"""
        t = self.tri.get(ctx2 + ctx1 + ch, 0)
        b = self.bi.get(ctx1 + ch, 0)
        u = self.uni.get(ch, 0)
        p3 = t / self.tot_bi if self.tot_bi else 0
        p2 = b / self.total if self.total else 0
        p1 = u / self.total if self.total else 0
        lam = 0.55
        lam2 = 0.30
        p = lam * p3 + lam2 * p2 + (1 - lam - lam2) * p1
        if p <= 0:
            p = 1e-10
        return math.log(p)

    def score_break(self, left2, left1, right1, right2):
        """断点代价：断点处左右字是否相吸。
        若 left1/right1 紧密相连（联合概率高），则不该断。"""
        join = self.logp(left2, left1, right1)
        cut = self.logp(left1, right1, right2) if right2 else self.logp(left1, right1, "。")
        return join, cut


if __name__ == "__main__":
    lm = DomainLM()
    print("trigram:", len(lm.tri), "bigram:", len(lm.bi), "uni:", len(lm.uni))
    # 检验：明显的句界 vs 明显非句界
    tests = [
        ("深闺静处乐陶然又值三春景物妍", "花氯八侵藏", True),   # 韵文换韵
        ("话说大明正德之年", "有一段希奇故事", False),          # 中间断开
        ("小姐笑道", "你如何这般胡说", False),
        ("老爷夫人", "在上结亲", False),
    ]
    for l2, r, expect in tests:
        l1 = l2[-1]; r1 = r[0]; r2 = r[1] if len(r) > 1 else ""
        j, c = lm.score_break(l2[-2] if len(l2) >= 2 else "", l1, r1, r2)
        print(f"  '{l1}|{r1}'  join={j:.2f} cut={c:.2f}  差={c-j:+.2f}  期望断={expect}")
