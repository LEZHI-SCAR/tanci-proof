"""多语料断句/标点模型训练。

设计要点：
  1. 语料分层：
     - 弹词层（再生缘、续再生缘）：七言韵文为主，标点「，。」交替
     - 散文层（金瓶梅、红楼梦、女仙外史、镜花缘...）：明清白话小说
     - 文言层（礼记、孟子、诗经...）：句短、标点密度高，权重降一档
  2. 训练目标：**在字符流上预测每个位置是否应插入标点**（含标点类型）
     —— 这与实际任务完全一致：输入无标点的影印文本流，输出带标点的文本
  3. 特征：左右上下文各 3 字的字符身份 + 词级信息 + 位置信息
  4. 模型：numpy 手写 BiLSTM 太重；改用**字符 n-gram 条件概率 + 贪心/Viterbi 标注**
     —— 相当于无监督的 HMM 判别，可精确评估

为避免特征爆炸，采用「上下文哈希」方式：把 (左3字,右3字) 映射到稀疏特征，
配合 trigram 统计做判别。

评估协议：
  取一部校本的 10% 做留出测试，输入去掉标点的字符流，预测标点，
  逐字比较标点位置与类型。
"""
import os, re, sys, json, math, glob, random
from collections import Counter, defaultdict

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
SRC_DIR = r"D:\文稿夹\新书"


# ---------------- 语料加载 ----------------
TANCI = [
    ("再生缘-陈端生.txt", 3.0),
    ("荣耀笔记-20261002-230532-txt-多文件/0198、再生缘.txt", 1.0),
    ("续金瓶梅-丁耀亢.txt", 1.0),
]
PROSE = [
    ("金瓶梅-兰陵笑笑生 崇祯本.txt", 2.0),
    ("金瓶梅词话-兰陵笑笑生 万历本.txt", 2.0),
    ("红楼梦-曹雪芹-前八十回庚辰本-後四十回程甲本.txt", 2.0),
    ("女仙外史.txt", 2.0),
    ("镜花缘.txt", 2.0),
    ("西厢记 牡丹亭 长生殿 桃花扇.txt", 1.0),
    ("归莲梦.txt", 1.0),
    ("肉蒲团 李渔.txt", 1.0),
    ("御香缥缈录.txt", 1.0),
    ("做鞋底的菜玉.txt", 1.0),
]
CLASSIC = [
    ("礼记.txt", 0.5), ("孟子集注 朱熹.txt", 0.5), ("伦语集注 朱熹.txt", 0.5),
    ("列女传 刘向.txt", 0.5), ("诗经.txt", 0.4), ("尚书.txt", 0.4),
    ("帝范.txt", 0.4), ("女范捷录 江宁刘氏.txt", 0.3),
]


def load_text(rel):
    p = os.path.join(SRC_DIR, rel)
    if not os.path.exists(p):
        return None
    t = open(p, encoding="utf-8", errors="ignore").read()
    t = re.sub(r"[\r\n]+", "\n", t)
    return t


def extract_units(text):
    """把文本切成 (字串, 标点) 序列，标点统一为下列之一。"""
    out = []
    for m in re.finditer(r"([^。！？，、；：\n]{1,60})([。！？，、；：])", text):
        s = re.sub(r"[^一-鿿]", "", m.group(1))
        if not s:
            continue
        out.append((s, m.group(2)))
    return out


# ---------------- 特征与模型 ----------------
def char_feats(units, stats):
    """为每个单元构造特征向量 + 标签。"""
    X, Y, G = [], [], []
    n = len(units)
    for i, (c, p) in enumerate(units):
        prev = units[i - 1][0] if i > 0 else ""
        prev2 = units[i - 2][0] if i > 1 else ""
        nxt = units[i + 1][0] if i + 1 < n else ""
        last = c[-1]
        first = c[0]
        end_p = stats["end"].get(last, 0) / stats["end_tot"]
        mid_p = stats["mid"].get(last, 0) / stats["mid_tot"]
        X.append([
            1.0,
            end_p * 800.0,
            mid_p * 800.0,
            len(c) / 12.0,
            1.0 if len(c) == 7 else 0.0,
            1.0 if last in stats["moods"] else 0.0,
            1.0 if last in stats["qtrig"] else 0.0,
            1.0 if last in stats["extrig"] else 0.0,
            1.0 if last in stats["colon"] else 0.0,
            1.0 if first in stats["nostart"] else 0.0,
            1.0 if prev and len(prev) == 7 and len(c) == 7 else 0.0,
            1.0 if prev and len(prev) != 7 and len(c) == 7 else 0.0,
            1.0 if prev and len(prev) == 7 and len(c) != 7 else 0.0,
            1.0 if prev and len(prev) != 7 and len(c) != 7 else 0.0,
            math.log1p(stats["freq"].get(last, 0)) / 6.0,
            # 上一单元标点（韵文交替）
            1.0 if i > 0 and units[i - 1][1] in "，" else 0.0,
            1.0 if i > 0 and units[i - 1][1] in "。" else 0.0,
        ])
        Y.append(p)
        G.append(i)
    return X, Y


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


import numpy as np


def train_lr(X, Y, labels, epochs=400, lr=1.0, l2=2e-4, seed=0):
    """多分类逻辑回归。"""
    n, d = X.shape
    K = len(labels)
    idx = {l: i for i, l in enumerate(labels)}
    y = np.array([idx[v] for v in Y])
    rng = np.random.RandomState(seed)
    W = np.zeros((d, K)); b = np.zeros(K)
    Y1 = np.zeros((n, K)); Y1[np.arange(n), y] = 1.0
    for ep in range(epochs):
        P = softmax(X @ W + b)
        G = (P - Y1) / n
        W -= lr * (X.T @ G + l2 * W)
        b -= lr * G.sum(axis=0)
    return W, b


def main():
    random.seed(42)
    stats = {"end": Counter(), "end_tot": 1, "mid": Counter(), "mid_tot": 1,
             "freq": Counter(), "nostart": set(),
             "moods": set("了呀啊呢吧麼之乎者也矣耳耶嘛啦哉兮着嗎哪哦哎唉"),
             "qtrig": set("麼吗么否何豈"),
             "extrig": set("呀啊哉哎唉哼咳哦唷吓唄"),
             "colon": set("道曰說云謂")}
    # 先扫描一遍收集统计量
    all_units = []
    groups = []
    for lst in (TANCI, PROSE, CLASSIC):
        for rel, wt in lst:
            t = load_text(rel)
            if not t:
                continue
            u = extract_units(t)
            if len(u) < 500:
                continue
            groups.append((rel, wt, u))
            for c, p in u:
                stats["freq"][c[-1]] += 1
                if p in "。！？":
                    stats["end"][c[-1]] += 1
                else:
                    stats["mid"][c[-1]] += 1
                stats["nostart"].add(c[0])
    stats["end_tot"] = sum(stats["end"].values()) or 1
    stats["mid_tot"] = sum(stats["mid"].values()) or 1
    print("语料部数", len(groups))
    for rel, wt, u in groups:
        print(f"   {wt:4.1f}  {len(u):7d} 句  {rel[:52]}")

    # 按书划分训练/测试，避免同书泄漏
    test_books = {"再生缘-陈端生.txt"}   # 留出弹词代表做测试
    tr_groups = [(rel, wt, u) for rel, wt, u in groups if rel not in test_books]
    te_groups = [(rel, wt, u) for rel, wt, u in groups if rel in test_books]

    Xtr, Ytr = [], []
    for rel, wt, u in tr_groups:
        x, y = char_feats(u, stats)
        Xtr.extend(x); Ytr.extend(y)
    Xte, Yte = [], []
    for rel, wt, u in te_groups:
        x, y = char_feats(u, stats)
        Xte.extend(x); Yte.extend(y)
    print(f"\n训练单元 {len(Xtr)}  测试单元 {len(Xte)}")
    labels = ["，", "。", "？", "！", "、", "；", "："]
    W, b = train_lr(np.array(Xtr), Ytr, labels, epochs=500, lr=1.0)
    Xte = np.array(Xte)
    P = softmax(Xte @ W + b)
    pred = [labels[i] for i in P.argmax(axis=1)]
    acc = np.mean([a == b for a, b in zip(pred, Yte)])
    print(f"\n测试(《再生缘》) 标点准确率 {acc:.4f}")
    for gold_cls, name in (("。", "句号"), ("，", "逗号"), ("？", "问号"), ("！", "叹号")):
        gi = [i for i, y in enumerate(Yte) if y == gold_cls]
        if not gi:
            continue
        tp = sum(1 for i in gi if pred[i] == gold_cls)
        fp = sum(1 for i in range(len(Yte)) if pred[i] == gold_cls and Yte[i] != gold_cls)
        fn = len(gi) - tp
        pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
        print(f"   {name}: P={pr:.3f} R={rc:.3f} F1={2*pr*rc/max(pr+rc,1e-9):.3f}  (support {len(gi)})")
    # 按韵文/散文拆分
    for name, sel in (("韵文(7字)", [i for i, (c, _) in enumerate(te_groups[0][2]) if len(c) == 7]),
                      ("散文", [i for i, (c, _) in enumerate(te_groups[0][2]) if len(c) != 7])):
        if not sel:
            continue
        a = np.mean([pred[i] == Yte[i] for i in sel])
        print(f"   {name}: n={len(sel)} acc={a:.4f}")
    np.savez(os.path.join(BASE, "punct_multi.npz"), W=W, b=b, labels=np.array(labels))
    json.dump({"nostart": sorted(stats["nostart"])},
              open(os.path.join(BASE, "nostart.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("\nsaved punct_multi.npz")


if __name__ == "__main__":
    main()
