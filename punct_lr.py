"""标点判别模型：从《再生缘》训练逻辑回归，判断每个位置应否断句及断何种标点。

标签：0=句中(，、；：) 1=句末(。) 2=问(？) 3=叹(！)
特征（全部基于字符身份与邻域，无外部词典）：
  f1  前一字是否高频句末字
  f2  前一字的「句末概率」（来自语料统计）
  f3  前一字的「句中概率」
  f4  当前单元字数 == 7（韵文）
  f5  当前单元字数
  f6  上一单元末尾字
  f7  当前单元首字
  f8  前一字是否语气词
  f9  前一字是否「道/曰/说」类引语引导词
  f10 前一字是否疑问/叹号触发字
  f11 相邻两个单元字数是否相同（韵文对句特征）

用 numpy 手写逻辑回归（多分类，softmax + 交叉熵），不依赖 sklearn。
"""
import os, re, json, math
import numpy as np
from collections import Counter, defaultdict

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
SRC = r"D:\文稿夹\新书\再生缘-陈端生.txt"

MOODS = set("了呀啊呢吧麼之乎者也矣耳耶嘛啦哉兮着嗎哪呀哦哎")
COLON_TRIG = set("道曰說云謂問答")
Q_TRIG = set("麼吗么否何豈豈豈那豈")
EX_TRIG = set("呀啊哉哎唉哼咳哦唷吓")


def feats(prev_char, prev2, unit_len, prev_unit_len, first_char, stats):
    """构造特征向量。"""
    end_p = stats["end"].get(prev_char, 0) / stats["end_tot"]
    mid_p = stats["mid"].get(prev_char, 0) / stats["mid_tot"]
    v = [
        1.0,
        1.0 if prev_char in MOODS else 0.0,
        end_p * 1000.0,
        mid_p * 1000.0,
        1.0 if unit_len == 7 else 0.0,
        unit_len / 10.0,
        1.0 if prev_unit_len == unit_len else 0.0,
        1.0 if prev_char in COLON_TRIG else 0.0,
        1.0 if prev_char in Q_TRIG else 0.0,
        1.0 if prev_char in EX_TRIG else 0.0,
        1.0 if first_char and first_char in stats["nostart"] else 0.0,
        math.log1p(stats["freq"].get(prev_char, 0)) / 5.0,
    ]
    return v


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train(X, Y, n_cls=4, epochs=300, lr=0.5, l2=1e-4, seed=0):
    np.random.seed(seed)
    n, d = X.shape
    W = np.zeros((d, n_cls))
    b = np.zeros(n_cls)
    Y1 = np.zeros((n, n_cls))
    Y1[np.arange(n), Y] = 1.0
    for ep in range(epochs):
        P = softmax(X @ W + b)
        G = (P - Y1) / n
        GW = X.T @ G + l2 * W
        gb = G.sum(axis=0)
        W -= lr * GW
        b -= lr * gb
    return W, b


def build_corpus():
    t = open(SRC, encoding="utf-8").read()
    i = t.find("第一回"); i = t.find("第一回", i + 10)
    body = t[i:]
    lines = [l.strip() for l in body.split("\n") if l.strip()]
    units = []          # (text, punct)
    for ln in lines:
        sents = re.findall(r"([^。！？，、；：]{1,30})([。！？，、；：])", ln)
        for s, p in sents:
            c = re.sub(r"[^一-鿿]", "", s)
            if c:
                units.append((c, p))
    return units


def main():
    units = build_corpus()
    print("单元数", len(units))

    # 统计量
    end_c, mid_c, freq_c, nostart = Counter(), Counter(), Counter(), set()
    for c, p in units:
        ch = c[-1]
        freq_c[ch] += 1
        if p in "。！？":
            end_c[ch] += 1
        else:
            mid_c[ch] += 1
    # 不能作句首的字
    for c, p in units:
        if c:
            nostart.add(c[0])
    stats = {"end": end_c, "end_tot": sum(end_c.values()) or 1,
             "mid": mid_c, "mid_tot": sum(mid_c.values()) or 1,
             "freq": freq_c, "nostart": nostart}
    print("句末字种类", len(end_c), " 句中字种类", len(mid_c))

    # 训练样本：每个单元末字 -> 标签
    X, Y = [], []
    lab = {"。": 1, "？": 2, "！": 3, "，": 0, "、": 0, "；": 0, "：": 0}
    prev_len = 0
    for c, p in units:
        prev_char = c[-1]
        prev2 = c[-2] if len(c) >= 2 else ""
        X.append(feats(prev_char, prev2, len(c), prev_len, c[0], stats))
        Y.append(lab.get(p, 0))
        prev_len = len(c)
    X = np.array(X, dtype=np.float64); Y = np.array(Y)
    # 划分
    rng = np.random.RandomState(42)
    idx = rng.permutation(len(X))
    ntr = int(len(X) * 0.92)
    tr, te = idx[:ntr], idx[ntr:]
    print("训练", len(tr), "测试", len(te))
    W, b = train(X[tr], Y[tr], epochs=400, lr=1.0)
    P = softmax(X[te] @ W + b)
    pred = P.argmax(axis=1)
    acc = (pred == Y[te]).mean()
    print(f"测试准确率 {acc:.4f}")
    # 二分类（句末 vs 句中）F1
    gold_end = (Y[te] != 0).astype(int)
    pred_end = (pred != 0).astype(int)
    tp = ((gold_end == 1) & (pred_end == 1)).sum()
    fp = ((gold_end == 0) & (pred_end == 1)).sum()
    fn = ((gold_end == 1) & (pred_end == 0)).sum()
    pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
    print(f"句末判定 P={pr:.4f} R={rc:.4f} F1={2*pr*rc/max(pr+rc,1e-9):.4f}")
    print("类别分布 训练:", np.bincount(Y[tr], minlength=4),
          " 测试:", np.bincount(Y[te], minlength=4))
    np.savez(os.path.join(BASE, "punct_lr.npz"), W=W, b=b)
    json.dump({"nostart": sorted(nostart)},
              open(os.path.join(BASE, "nostart.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("saved punct_lr.npz")


if __name__ == "__main__":
    main()
