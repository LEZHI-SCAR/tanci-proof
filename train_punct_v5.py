"""标点模型 v5 —— scipy.sparse + L-BFGS（替代 v4 的 torch 稀疏路径）。

v4 用 torch 稀疏张量做小批量切片失败（aten::index.Tensor 不支持 SparseCPU）。
本版改用 scipy.sparse.csr_matrix + scipy.optimize.minimize(L-BFGS)：
  - 特征矩阵 CSR：51 万样本 × 4115 维，仅 970 万非零，内存 ~200MB
  - 一次稀疏矩阵乘法即可算全量梯度，L-BFGS 收敛快且解精确
输出：punct_model_v5.json
"""
import os, re, json, math, random, sys, time
from collections import Counter
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
SRC = r"D:\文稿夹\新书"
OUT = os.path.join(BASE, "punct_model_v5.json")

TANCI = [("再生缘-陈端生.txt", 3.0), ("荣耀笔记-20261002-230532-txt-多文件/0198、再生缘.txt", 1.0),
         ("续金瓶梅-丁耀亢.txt", 1.0)]
PROSE = [("金瓶梅-兰陵笑笑生 崇祯本.txt", 2.0), ("金瓶梅词话-兰陵笑笑生 万历本.txt", 2.0),
         ("红楼梦-曹雪芹-前八十回庚辰本-後四十回程甲本.txt", 2.0), ("女仙外史.txt", 2.0),
         ("镜花缘.txt", 2.0), ("西厢记-牡丹亭-长生殿-桃花扇.txt", 1.0), ("归莲梦.txt", 1.0)]
CLASSIC = [("帝范.txt", 0.4)]

LAB = {"。": 1, "？": 2, "！": 3, "，": 0, "、": 0, "；": 0, "：": 0}
H = 4096
BASE_DIM = 19


def extract_units(text):
    out = []
    for m in re.finditer(r"([^。！？，、；；：\n]{1,60})([。！？，、；：])", text):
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


def featurize(units, stats, prev_labs=None):
    """用 punctfeat 统一实现，保证与推理端一致。

    prev_labs: 若给出，则用其作为「前一句标点」（推理第二轮的做法）；
               若为 None，则使用 units 中自带的标点（训练第一轮/teacher forcing）。
    """
    import punctfeat
    if prev_labs is None:
        src = units
    else:
        src = [(units[i][0], prev_labs[i]) for i in range(len(units))]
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
                      shape=(len(units), BASE_DIM + H))
    return X, np.array(ys, dtype=np.int64)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def main():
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

    t0 = time.time()
    dim = BASE_DIM + H
    K = 4

    def fit(X, Y, iters=400):
        cnt = np.bincount(Y, minlength=K).astype(float)
        sw = np.sqrt(cnt.sum() / np.maximum(cnt, 1))
        Y1 = np.zeros((len(Y), K), dtype=np.float32)
        Y1[np.arange(len(Y)), Y] = 1.0
        SW = sw[Y][:, None]

        def obj(w):
            W = w[:dim * K].reshape(dim, K)
            b = w[dim * K:]
            Z = X @ W + b
            Z = Z - Z.max(axis=1, keepdims=True)
            P = np.exp(Z); P /= P.sum(axis=1, keepdims=True)
            loss = float(-np.sum(Y1 * np.log(np.clip(P, 1e-12, None)) * SW) / len(Y))
            G = (P - Y1) * SW / len(Y)
            gW = X.T @ G
            gb = G.sum(axis=0)
            l2 = 1e-6
            loss += 0.5 * l2 * float(np.sum(W * W))
            gW += l2 * W
            return loss, np.concatenate([gW.ravel(), gb])

        w0 = np.zeros(dim * K + K, dtype=np.float64)
        r = minimize(obj, w0, jac=True, method="L-BFGS-B",
                     options={"maxiter": iters, "maxcor": 20,
                              "ftol": 1e-14, "gtol": 1e-9})
        W = r.x[:dim * K].reshape(dim, K)
        b = r.x[dim * K:]
        return W, b, r

    def infer(X, W, b):
        Z = X @ W + b
        Z = Z - Z.max(axis=1, keepdims=True)
        P = np.exp(Z); P /= P.sum(axis=1, keepdims=True)
        return P

    # ---- 阶段 1：teacher forcing（用真实前句标点）----
    Xtr, Ytr = featurize(tr, stats, prev_labs=None)
    Xte, Yte = featurize(te, stats, prev_labs=None)
    print("特征完成 %.0fs  nnz=%d" % (time.time() - t0, Xtr.nnz), flush=True)
    cnt = np.bincount(Ytr, minlength=K).astype(float)
    print("类别分布", cnt.tolist(), flush=True)
    print("阶段1 训练(teacher forcing) ...", flush=True)
    W1, b1, r1 = fit(Xtr, Ytr, iters=300)
    print("  阶段1 完成 %s (%.0fs)" % (r1.message, time.time() - t0), flush=True)

    # ---- 阶段 2：用阶段1模型预测标点，作为「前一句标点」重训 ----
    names = ["，", "。", "？", "！"]
    def infer_labs(X, W, b, n):
        P = infer(X, W, b)
        idx = P.argmax(axis=1)
        return [names[j] for j in idx]

    pred_tr1 = infer_labs(Xtr, W1, b1, len(Ytr))
    pred_te1 = infer_labs(Xte, W1, b1, len(Yte))
    print("  阶段1 测试 acc %.4f" % float((np.array([LAB.get(x,0) for x in pred_te1]) == Yte).mean()), flush=True)

    Xtr2, Ytr2 = featurize(tr, stats, prev_labs=pred_tr1)
    Xte2, Yte2 = featurize(te, stats, prev_labs=pred_te1)
    print("阶段2 训练(用预测上下文) ...", flush=True)
    W2, b2, r2 = fit(Xtr2, Ytr2, iters=300)
    print("  阶段2 完成 %s (%.0fs)" % (r2.message, time.time() - t0), flush=True)

    W, b = W2, b2
    Xtr, Ytr, Xte, Yte = Xtr2, Ytr2, Xte2, Yte2

    # ---- 评估 ----
    def evaluate(X, Y, tag):
        pred = (X @ W + b).argmax(1)
        acc = float((pred == Y).mean())
        names = ["，", "。", "？", "！"]
        print("\n[%s] 准确率 %.4f" % (tag, acc))
        for k in range(K):
            tp = int(((pred == k) & (Y == k)).sum())
            fp = int(((pred == k) & (Y != k)).sum())
            fn = int(((pred != k) & (Y == k)).sum())
            P = tp / max(1, tp + fp); R = tp / max(1, tp + fn)
            F = 2 * P * R / max(1e-9, P + R)
            print("   %s  P %.3f R %.3f F1 %.3f  (tp %d fp %d fn %d)" % (names[k], P, R, F, tp, fp, fn))
        return pred

    pred_te = evaluate(Xte, Yte, "测试集《再生缘》")
    pred_tr = evaluate(Xtr, Ytr, "训练集")
    vm = np.array([len(c) == 7 for c, _ in te])
    if vm.any():
        print("\n  韵文(7字) acc %.4f" % float((pred_te[vm] == Yte[vm]).mean()))
    if (~vm).any():
        print("  散文 acc %.4f" % float((pred_te[~vm] == Yte[~vm]).mean()))

    json.dump({"W": W.tolist(), "b": b.tolist(),
               "dim": dim, "H": H, "base_dim": BASE_DIM,
               "stats": {"end": dict(end_c.most_common(8000)),
                         "end_tot": stats["end_tot"],
                         "mid": dict(mid_c.most_common(8000)),
                         "mid_tot": stats["mid_tot"],
                         "freq": dict(freq_c.most_common(8000)),
                         "nostart": sorted(nostart)[:8000]}},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    print("\n已写出", OUT)


if __name__ == "__main__":
    main()
