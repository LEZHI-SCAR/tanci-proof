"""标点模型 v3：修正问/叹号，增加上下文特征。

v2 评估结果：
  句号 F1=0.796  逗号 F1=0.820  但 问号/叹号 F1=0（样本少+特征不足）
  韵文 acc=0.88  散文 acc=0.57

改进：
  1. 问号/叹号：加入触发字的强特征（么/否/何/豈 -> ？；呀/啊/哉/咳 -> ！）
  2. 散文：加入「当前单元首字 + 下一单元首字」的共现特征（用稀疏哈希）
  3. 类别不平衡：问/叹样本过少，用 class_weight 补偿
"""
import os, re, json, math, random, sys
from collections import Counter
import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
SRC_DIR = r"D:\文稿夹\新书"

TANCI = [("再生缘-陈端生.txt", 3.0), ("荣耀笔记-20261002-230532-txt-多文件/0198、再生缘.txt", 1.0),
         ("续金瓶梅-丁耀亢.txt", 1.0)]
PROSE = [("金瓶梅-兰陵笑笑生 崇祯本.txt", 2.0), ("金瓶梅词话-兰陵笑笑生 万历本.txt", 2.0),
         ("红楼梦-曹雪芹-前八十回庚辰本-後四十回程甲本.txt", 2.0), ("女仙外史.txt", 2.0),
         ("镜花缘.txt", 2.0), ("西厢记 牡丹亭 长生殿 桃花扇.txt", 1.0), ("归莲梦.txt", 1.0)]
CLASSIC = [("帝范.txt", 0.4)]

MOODS = set("了呀啊呢吧麼之乎者也矣耳耶嘛啦哉兮着嗎哪哦哎唉")
COLON_TRIG = set("道曰說云謂")
Q_TRIG = set("麼吗么否何豈豈")
EX_TRIG = set("呀啊哉哎唉哼咳哦唷吓唄")
LAB = {"。": 1, "？": 2, "！": 3, "，": 0, "、": 0, "；": 0, "：": 0}


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def extract_units(text):
    out = []
    for m in re.finditer(r"([^。！？，、；：\n]{1,60})([。！？，、；：])", text):
        s = re.sub(r"[^一-鿿]", "", m.group(1))
        if s:
            out.append((s, m.group(2)))
    return out


def build_groups():
    groups = []
    for lst in (TANCI, PROSE, CLASSIC):
        for rel, wt in lst:
            p = os.path.join(SRC_DIR, rel)
            if not os.path.exists(p):
                continue
            t = open(p, encoding="utf-8", errors="ignore").read()
            u = extract_units(t)
            if len(u) < 500:
                continue
            groups.append((rel, wt, u))
    return groups


def make_feats(units, stats):
    """特征：末字类 + 单元长度 + 邻域标点 + 哈希化的首字/末字对。"""
    X, Y = [], []
    n = len(units)
    H = 1024
    for i, (c, p) in enumerate(units):
        last = c[-1]; first = c[0]
        prev = units[i - 1][0] if i > 0 else ""
        prev_lab = units[i - 1][1] if i > 0 else ""
        nxt = units[i + 1][0] if i + 1 < n else ""
        end_p = stats["end"].get(last, 0) / stats["end_tot"]
        mid_p = stats["mid"].get(last, 0) / stats["mid_tot"]
        row = [
            1.0,
            end_p * 800.0,
            mid_p * 800.0,
            len(c) / 12.0,
            1.0 if len(c) == 7 else 0.0,
            1.0 if last in MOODS else 0.0,
            1.0 if last in Q_TRIG else 0.0,
            1.0 if last in EX_TRIG else 0.0,
            1.0 if last in COLON_TRIG else 0.0,
            1.0 if first in stats["nostart"] else 0.0,
            1.0 if prev and len(prev) == 7 and len(c) == 7 else 0.0,
            1.0 if prev and len(prev) != 7 and len(c) == 7 else 0.0,
            1.0 if prev and len(prev) == 7 and len(c) != 7 else 0.0,
            1.0 if prev and len(prev) != 7 and len(c) != 7 else 0.0,
            math.log1p(stats["freq"].get(last, 0)) / 6.0,
            1.0 if prev_lab == "，" else 0.0,
            1.0 if prev_lab == "。" else 0.0,
            1.0 if prev_lab in "？" else 0.0,
            1.0 if prev_lab in "！" else 0.0,
        ]
        # 哈希特征：末字、前字+末字、末字+后字
        def h(s, H=1024):
            v = 0
            for ch in s:
                v = (v * 131 + ord(ch)) & 0x7FFFFFFF
            return v % H
        row += [0.0] * H
        row[18 + h(last, H)] += 1.0
        if prev:
            row[18 + h(prev[-1] + last, H)] += 1.0
        if nxt:
            row[18 + h(last + nxt[0], H)] += 1.0
        X.append(row)
        Y.append(LAB.get(p, 0))
        if (i + 1) % 100000 == 0:
            print(f"    特征 {i+1}/{n}", flush=True)
    print("    特征完成", flush=True)
    return np.array(X, dtype=np.float32), np.array(Y)


def train(X, Y, K, epochs=260, lr=1.2, l2=3e-4, cw=None):
    n, d = X.shape
    W = np.zeros((d, K)); b = np.zeros(K)
    Y1 = np.zeros((n, K)); Y1[np.arange(n), Y] = 1.0
    if cw is not None:
        sw = np.array([cw[y] for y in Y])
    else:
        sw = np.ones(n)
    for ep in range(epochs):
        P = softmax(X @ W + b)
        G = (P - Y1) * sw[:, None] / n
        W -= lr * (X.T @ G + l2 * W)
        b -= lr * G.sum(axis=0)
    return W, b


def main():
    random.seed(42); np.random.seed(42)
    groups = build_groups()
    print("语料部数", len(groups))
    end_c, mid_c, freq_c, nostart = Counter(), Counter(), Counter(), set()
    for rel, wt, u in groups:
        print(f"   {wt:4.1f} {len(u):7d} 句  {rel[:50]}")
        for c, p in u:
            freq_c[c[-1]] += 1
            (end_c if p in "。！？" else mid_c)[c[-1]] += 1
            nostart.add(c[0])
    stats = {"end": end_c, "end_tot": sum(end_c.values()) or 1,
             "mid": mid_c, "mid_tot": sum(mid_c.values()) or 1,
             "freq": freq_c, "nostart": nostart}

    test_books = {"再生缘-陈端生.txt"}
    tr = [(r, w, u) for r, w, u in groups if r not in test_books]
    te = [(r, w, u) for r, w, u in groups if r in test_books]
    Xtr, Ytr = make_feats([x for _, _, u in tr for x in u], stats)
    te_units = [x for _, _, u in te for x in u]
    Xte, Yte = make_feats(te_units, stats)
    print(f"训练 {len(Xtr)}  测试 {len(Xte)}  维度 {Xtr.shape[1]}")

    # 类别权重（问/叹样本少）
    cnt = np.bincount(Ytr, minlength=4).astype(float)
    cw = {i: float(np.sqrt(cnt.sum() / max(cnt[i], 1))) for i in range(4)}
    print("类别权重", {k: round(v, 2) for k, v in cw.items()})

    W, b = train(Xtr.astype(np.float32), Ytr, 4, epochs=150, lr=2.0, cw=cw)
    P = softmax(Xte.astype(np.float32) @ W + b)
    pred = P.argmax(axis=1)
    labels = ["，", "。", "？", "！"]
    acc = (pred == Yte).mean()
    print(f"\n测试(《再生缘》) acc={acc:.4f}")
    for k, name in enumerate(["逗号", "句号", "问号", "叹号"]):
        gi = np.where(Yte == k)[0]
        if not len(gi):
            continue
        tp = int(((pred == k) & (Yte == k)).sum())
        fp = int(((pred == k) & (Yte != k)).sum())
        fn = int(len(gi) - tp)
        pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
        print(f"   {name}: P={pr:.3f} R={rc:.3f} F1={2*pr*rc/max(pr+rc,1e-9):.3f} (n={len(gi)})")
    for name, sel in (("韵文(7字)", [i for i, (c, _) in enumerate(te_units) if len(c) == 7]),
                      ("散文", [i for i, (c, _) in enumerate(te_units) if len(c) != 7])):
        s = np.array(sel)
        print(f"   {name}: n={len(s)} acc={(pred[s]==Yte[s]).mean():.4f}")
    np.savez(os.path.join(BASE, "punct_multi.npz"), W=W.astype(np.float32), b=b.astype(np.float32), labels=np.array(labels))
    json.dump({"nostart": sorted(nostart)},
              open(os.path.join(BASE, "nostart.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("saved punct_multi.npz")


if __name__ == "__main__":
    main()
