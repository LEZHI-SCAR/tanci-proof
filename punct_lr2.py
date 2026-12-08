"""标点判别模型 v2：加入「上一单元标点」特征（编码韵文交替规律）+ 交替规则融合。

标签：0=句中(，、；：) 1=句末(。) 2=问(？) 3=叹(！)

融合策略：
  - 韵文（7 字）：主要靠「，。交替」规则，用 LR 作校正
  - 散文（非 7 字）：主要靠 LR
"""
import os, re, json, math
import numpy as np
from collections import Counter

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
SRC = r"D:\文稿夹\新书\再生缘-陈端生.txt"

MOODS = set("了呀啊呢吧麼之乎者也矣耳耶嘛啦哉兮着嗎哪哦哎唉")
COLON_TRIG = set("道曰說云謂")
Q_TRIG = set("麼吗么否何豈")
EX_TRIG = set("呀啊哉哎唉哼咳哦唷吓唄")
LAB = {"。": 1, "？": 2, "！": 3, "，": 0, "、": 0, "；": 0, "：": 0}


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def make_feats(units, stats):
    """units: [(text, label)]。返回 X, Y。"""
    X, Y = [], []
    n = len(units)
    for i, (c, lab) in enumerate(units):
        prev_char = c[-1]
        prev_len = len(units[i - 1][0]) if i > 0 else 0
        prev_lab = units[i - 1][1] if i > 0 else 0
        prev2 = units[i - 2][0] if i >= 2 else ""
        end_p = stats["end"].get(prev_char, 0) / stats["end_tot"]
        mid_p = stats["mid"].get(prev_char, 0) / stats["mid_tot"]
        X.append([
            1.0,
            1.0 if prev_char in MOODS else 0.0,
            end_p * 1000.0,
            mid_p * 1000.0,
            1.0 if len(c) == 7 else 0.0,
            len(c) / 10.0,
            1.0 if prev_len == len(c) else 0.0,
            1.0 if prev_char in COLON_TRIG else 0.0,
            1.0 if prev_char in Q_TRIG else 0.0,
            1.0 if prev_char in EX_TRIG else 0.0,
            1.0 if c and c[0] in stats["nostart"] else 0.0,
            math.log1p(stats["freq"].get(prev_char, 0)) / 5.0,
            # --- 交替相关 ---
            1.0 if prev_lab == 0 else 0.0,      # 上句是句中(逗号) -> 本句大概该句末
            1.0 if prev_lab == 1 else 0.0,      # 上句是句号
            1.0 if (prev_len == 7 and len(c) == 7) else 0.0,
            1.0 if (prev_len != 7 and len(c) == 7) else 0.0,
            1.0 if (prev_len == 7 and len(c) != 7) else 0.0,
            1.0 if prev_char == prev2 else 0.0,
        ])
        Y.append(lab)
    return np.array(X, dtype=np.float64), np.array(Y)


def train(X, Y, n_cls=4, epochs=500, lr=1.0, l2=1e-4):
    n, d = X.shape
    W = np.zeros((d, n_cls)); b = np.zeros(n_cls)
    Y1 = np.zeros((n, n_cls)); Y1[np.arange(n), Y] = 1.0
    for _ in range(epochs):
        P = softmax(X @ W + b)
        G = (P - Y1) / n
        W -= lr * (X.T @ G + l2 * W)
        b -= lr * G.sum(axis=0)
    return W, b


def build():
    t = open(SRC, encoding="utf-8").read()
    i = t.find("第一回"); i = t.find("第一回", i + 10)
    body = t[i:]
    lines = [l.strip() for l in body.split("\n") if l.strip()]
    units = []
    for ln in lines:
        for s, p in re.findall(r"([^。！？，、；：]{1,30})([。！？，、；：])", ln):
            c = re.sub(r"[^一-鿿]", "", s)
            if c:
                units.append((c, LAB.get(p, 0)))
    end_c, mid_c, freq_c, nostart = Counter(), Counter(), Counter(), set()
    for c, lab in units:
        ch = c[-1]
        freq_c[ch] += 1
        (end_c if lab != 0 else mid_c)[ch] += 1
        nostart.add(c[0])
    stats = {"end": end_c, "end_tot": sum(end_c.values()) or 1,
             "mid": mid_c, "mid_tot": sum(mid_c.values()) or 1,
             "freq": freq_c, "nostart": nostart}
    return units, stats


def evaluate(units, W, b, stats):
    X, Y = make_feats(units, stats)
    P = softmax(X @ W + b)
    pred = P.argmax(axis=1)
    acc = (pred == Y).mean()
    ge = (Y != 0).astype(int); pe = (pred != 0).astype(int)
    tp = ((ge == 1) & (pe == 1)).sum(); fp = ((ge == 0) & (pe == 1)).sum(); fn = ((ge == 1) & (pe == 0)).sum()
    pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
    f1 = 2 * pr * rc / max(pr + rc, 1e-9)
    print(f"  全域: acc={acc:.4f}  句末 P={pr:.4f} R={rc:.4f} F1={f1:.4f}")
    # 分韵文/散文看
    for name, sel in (("韵文(7字)", [i for i, (c, _) in enumerate(units) if len(c) == 7]),
                      ("散文", [i for i, (c, _) in enumerate(units) if len(c) != 7])):
        if not sel:
            continue
        s = np.array(sel)
        a = (pred[s] == Y[s]).mean()
        ge = (Y[s] != 0).astype(int); pe = (pred[s] != 0).astype(int)
        tp = ((ge == 1) & (pe == 1)).sum(); fp = ((ge == 0) & (pe == 1)).sum(); fn = ((ge == 1) & (pe == 0)).sum()
        pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
        print(f"  {name}: n={len(s)} acc={a:.4f} 句末P={pr:.4f} R={rc:.4f} F1={2*pr*rc/max(pr+rc,1e-9):.4f}")
    return pred


def main():
    units, stats = build()
    print("单元数", len(units))
    X, Y = make_feats(units, stats)
    rng = np.random.RandomState(42)
    idx = rng.permutation(len(X))
    ntr = int(len(X) * 0.92)
    tr, te = idx[:ntr], idx[ntr:]
    W, b = train(X[tr], Y[tr])
    print("测试集评估:")
    evaluate([units[i] for i in te], W, b, stats)
    # 重训全量
    W, b = train(X, Y, epochs=600)
    np.savez(os.path.join(BASE, "punct_lr.npz"), W=W, b=b)
    print("\n已保存全量模型")

    # ---- 融合交替规则 ----
    print("\n=== 融合交替规则 ===")
    def fuse(units, W, b, stats):
        X, _ = make_feats(units, stats)
        P = softmax(X @ W + b)
        out = []
        for i, (c, gold) in enumerate(units):
            p = P[i]
            if len(c) == 7:
                # 韵文：交替规则优先
                if p[2] > 0.25:
                    lab = 2
                elif p[3] > 0.20:
                    lab = 3
                else:
                    # 上一句是逗号 -> 本句句号；上一句是句号 -> 本句逗号
                    prev_lab = units[i - 1][1] if i > 0 else 0
                    prev_len = len(units[i - 1][0]) if i > 0 else 0
                    if prev_len == 7 and prev_lab == 0:
                        lab = 1
                    elif prev_len == 7 and prev_lab == 1:
                        lab = 0
                    else:
                        lab = p.argmax()
            else:
                lab = p.argmax()
                if lab == 1 and p[0] > p[1]:
                    lab = 0
            out.append(lab)
        return out
    pred = fuse([units[i] for i in te], W, b, stats)
    gold = [units[i][1] for i in te]
    acc = np.mean([a == b for a, b in zip(pred, gold)])
    print(f"融合后 acc={acc:.4f}")
    for name, sel in (("韵文(7字)", [i for i, (c, _) in enumerate([units[i] for i in te]) if len(c) == 7]),
                      ("散文", [i for i, (c, _) in enumerate([units[i] for i in te]) if len(c) != 7])):
        s = np.array(sel)
        a = np.mean([pred[i] == gold[i] for i in s])
        print(f"  {name}: n={len(s)} acc={a:.4f}")


if __name__ == "__main__":
    main()
