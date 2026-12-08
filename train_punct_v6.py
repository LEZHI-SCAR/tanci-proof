"""标点模型 v6 —— numpy 小批量 Adam + 特征标准化。

前几版的问题与对策：
  v5(L-BFGS)：特征尺度差异巨大（对数概率约 -8、哈希特征为 1），
             导致目标函数病态、L-BFGS 撞迭代上限不收敛。
  对策：
    1. 对基础特征做 z-score 标准化（哈希特征保持 0/1 二值，不标准化）
    2. 改用小批量 Adam（稠密 W 仅 4115×4，参数少、更新稳、收敛快）
    3. 严格避免标签泄漏：特征里只放「前一句标点」，不放「当前句标点」

两阶段训练：
  阶段1 用真实前句标点（teacher forcing）训练
  阶段2 用阶段1的预测标点作前句标点重训，消除训练/推理分布差

输出：punct_model_v6.json
"""
import os, re, json, math, random, sys, time
from collections import Counter
import numpy as np
import scipy.sparse as sp

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
SRC = r"D:\文稿夹\新书"
OUT = os.path.join(BASE, "punct_model_v6.json")

TANCI = [("再生缘-陈端生.txt", 3.0), ("荣耀笔记-20261002-230532-txt-多文件/0198、再生缘.txt", 1.0),
         ("续金瓶梅-丁耀亢.txt", 1.0)]
PROSE = [("金瓶梅-兰陵笑笑生 崇祯本.txt", 2.0), ("金瓶梅词话-兰陵笑笑生 万历本.txt", 2.0),
         ("红楼梦-曹雪芹-前八十回庚辰本-後四十回程甲本.txt", 2.0), ("女仙外史.txt", 2.0),
         ("镜花缘.txt", 2.0), ("西厢记-牡丹亭-长生殿-桃花扇.txt", 1.0), ("归莲梦.txt", 1.0)]
CLASSIC = [("帝范.txt", 0.4)]

LAB = {"。": 1, "？": 2, "！": 3, "，": 0, "、": 0, "；": 0, "：": 0}
NAMES = ["，", "。", "？", "！"]
H = 4096
BASE_DIM = 19
K = 4


def extract_units(text):
    out = []
    for m in re.finditer(r"([^。！？，、；：\n]{1,60})([。！？，、；：])", text):
        s = re.sub(r"[^一-鿿]", "", m.group(1))
        if s:
            out.append((s, m.group(2)))
    return out


def build_groups():
    groups = []
    for rel, wt in TANCI + PROSE + CLASSIC:
        p = os.path.join(SRC, rel)
        if not os.path.exists(p):
            print("  跳过(缺)", rel); continue
        try:
            t = open(p, encoding="utf-8", errors="ignore").read()
        except Exception:
            continue
        units = extract_units(t)
        if units:
            groups.append((rel, wt, units))
    return groups


def h(s):
    v = 0
    for ch in s:
        v = (v * 131 + ord(ch)) & 0x7FFFFFFF
    return v % H


def build_matrix(units, stats, prev_labs=None):
    """构造稀疏特征矩阵。

    特征定义完全复用 punctfeat.make_row，保证训练端与推理端零漂移。
    prev_labs=None 时用 units 自带标点（阶段1 teacher forcing）；
    否则用给定标点作为「前一句标点」（阶段2，与推理第二轮一致）。
    """
    import punctfeat
    src = units if prev_labs is None else [(units[i][0], prev_labs[i]) for i in range(len(units))]
    indptr = [0]; indices = []; data = []; ys = []
    for i, (c, p) in enumerate(units):
        row = punctfeat.make_row(src, i, stats, H, punctfeat.BASE_DIM)
        for k in sorted(row):
            indices.append(k); data.append(row[k])
        indptr.append(len(indices))
        ys.append(LAB.get(p, 0))
    X = sp.csr_matrix((np.array(data, dtype=np.float32),
                       np.array(indices, dtype=np.int32),
                       np.array(indptr, dtype=np.int32)),
                      shape=(len(units), punctfeat.BASE_DIM + H))
    return X, np.array(ys, dtype=np.int64)


def standardize(X, base_dim, mean=None, std=None):
    """只标准化前 base_dim 维基础特征；哈希维保持 0/1。"""
    if mean is None:
        sub = np.asarray(X[:, :base_dim].todense())
        mean = sub.mean(axis=0)
        std = sub.std(axis=0)
        std[std < 1e-6] = 1.0
    Xs = X.copy()
    # 稀疏矩阵按列缩放：对基础特征列做 (x-mean)/std
    rows = np.repeat(np.arange(X.shape[0]), np.diff(X.indptr))
    cols = X.indices
    vals = X.data.copy()
    m = cols < base_dim
    vals[m] = (vals[m] - mean[cols[m]]) / std[cols[m]]
    Xs.data = vals
    return Xs, mean, std


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train_adam(X, Y, epochs=8, lr=0.05, l2=1e-6, bs=4096, seed=0, sw=None):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    W = np.zeros((d, K), dtype=np.float32)
    b = np.zeros(K, dtype=np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    step = 0
    Y1 = np.zeros((n, K), dtype=np.float32)
    Y1[np.arange(n), Y] = 1.0
    if sw is None:
        sw = np.ones(n, dtype=np.float32)
    else:
        sw = sw.astype(np.float32)
    for ep in range(epochs):
        perm = rng.permutation(n)
        tot = 0.0
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            xb = X[idx].toarray()
            logits = xb @ W + b
            P = softmax(logits)
            G = (P - Y1[idx]) * sw[idx][:, None] / len(idx)
            gW = xb.T @ G + l2 * W
            gb = G.sum(axis=0)
            step += 1
            mW = 0.9 * mW + 0.1 * gW
            vW = 0.999 * vW + 0.001 * (gW * gW)
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * (gb * gb)
            mWh = mW / (1 - 0.9 ** step)
            vWh = vW / (1 - 0.999 ** step)
            mbh = mb / (1 - 0.9 ** step)
            vbh = vb / (1 - 0.999 ** step)
            W -= lr * mWh / (np.sqrt(vWh) + 1e-8)
            b -= lr * mbh / (np.sqrt(vbh) + 1e-8)
            tot += float(np.sum(-np.log(np.clip(P[np.arange(len(idx)), Y[idx]], 1e-12, None)))) * len(idx)
        print("    ep%d loss %.4f  (%.0fs)" % (ep, tot / n, time.time() - t_start), flush=True)
    return W, b


def main():
    global t_start
    t_start = time.time()
    random.seed(42); np.random.seed(42)
    groups = build_groups()
    print("语料部数", len(groups))
    end_c, mid_c, freq_c, nostart = Counter(), Counter(), Counter(), set()
    for rel, wt, u in groups:
        print(f"   {wt:4.1f}  {len(u):7d} 句  {rel[:46]}")
        for c, p in u:
            freq_c[c[-1]] += 1
            (end_c if p in "。！？" else mid_c)[c[-1]] += 1
            nostart.add(c[0])
    stats = {"end": end_c, "end_tot": sum(end_c.values()) or 1,
             "mid": mid_c, "mid_tot": sum(mid_c.values()) or 1,
             "freq": freq_c, "nostart": nostart}

    test_books = {"再生缘-陈端生.txt"}
    tr, te = [], []
    for rel, wt, u in groups:
        (te if rel in test_books else tr).extend(u)
    print("训练样本", len(tr), " 测试样本", len(te))

    print("构造特征 ...", flush=True)
    Xtr, Ytr = build_matrix(tr, stats)
    Xte, Yte = build_matrix(te, stats)
    Xtr, mean, std = standardize(Xtr, BASE_DIM)
    Xte, _, _ = standardize(Xte, BASE_DIM, mean, std)
    print("特征完成 %.0fs nnz=%d" % (time.time() - t_start, Xtr.nnz), flush=True)

    cnt = np.bincount(Ytr, minlength=K).astype(float)
    sw = np.sqrt(cnt.sum() / np.maximum(cnt, 1))[Ytr]
    print("类别分布", cnt.tolist())

    def infer(X, W, b):
        Z = X @ W + b
        return softmax(Z)

    def labs_from(P):
        return [NAMES[j] for j in P.argmax(axis=1)]

    def report(P, Y, tag):
        pred = P.argmax(axis=1)
        acc = float((pred == Y).mean())
        print("  [%s] acc %.4f" % (tag, acc))
        for k in range(K):
            tp = int(((pred == k) & (Y == k)).sum())
            fp = int(((pred == k) & (Y != k)).sum())
            fn = int(((pred != k) & (Y == k)).sum())
            P_ = tp / max(1, tp + fp); R = tp / max(1, tp + fn)
            print("     %s P %.3f R %.3f F1 %.3f" % (NAMES[k], P_, R, 2 * P_ * R / max(1e-9, P_ + R)))
        return acc

    # ---- 阶段1 ----
    print("阶段1 teacher forcing ...", flush=True)
    W1, b1 = train_adam(Xtr, Ytr, epochs=8, lr=0.05, sw=sw, seed=1)
    P1 = infer(Xte, W1, b1)
    report(P1, Yte, "阶段1 测试")
    pred_tr1 = labs_from(infer(Xtr, W1, b1))

    # ---- 阶段2 ----
    print("阶段2 用预测上下文 ...", flush=True)
    Xtr2, Ytr2 = build_matrix(tr, stats, prev_labs=pred_tr1)
    Xte2, Yte2 = build_matrix(te, stats, prev_labs=labs_from(P1))
    Xtr2, mean, std = standardize(Xtr2, BASE_DIM)
    Xte2, _, _ = standardize(Xte2, BASE_DIM, mean, std)
    W2, b2 = train_adam(Xtr2, Ytr2, epochs=8, lr=0.05, sw=sw, seed=2)
    P2 = infer(Xte2, W2, b2)
    report(P2, Yte2, "阶段2 测试")
    vm = np.array([len(c) == 7 for c, _ in te])
    pred2 = P2.argmax(axis=1)
    print("  韵文 acc %.4f  散文 acc %.4f"
          % (float((pred2[vm] == Yte2[vm]).mean()), float((pred2[~vm] == Yte2[~vm]).mean())))

    # 保存：把标准化参数一并写入，推理端复用
    json.dump({"W": W2.tolist(), "b": b2.tolist(),
               "dim": BASE_DIM + H, "H": H, "base_dim": BASE_DIM,
               "mean": mean.tolist(), "std": std.tolist(),
               "stats": {"end": dict(end_c.most_common(8000)),
                         "end_tot": stats["end_tot"],
                         "mid": dict(mid_c.most_common(8000)),
                         "mid_tot": stats["mid_tot"],
                         "freq": dict(freq_c.most_common(8000)),
                         "nostart": sorted(nostart)[:8000]}},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    print("\n已写出", OUT, " 总耗时 %.0fs" % (time.time() - t_start))


if __name__ == "__main__":
    main()
