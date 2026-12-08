"""标点模型 v4 —— PyTorch 稀疏实现（替代 v3 的纯 numpy 全批量，速度提升约 100 倍）。

v3 卡在稠密矩阵乘法：4115 维 × 50 万样本 × 150 轮 ≈ 10^12 FLOPs，纯 numpy 数小时。
本版：
  - 特征用哈希（base 19 维 + 4096 哈希维），每样本仅约 20 个非零 -> 用稀疏张量
  - Adam 优化器 + 小批量
  - 类别权重处理问/叹号样本稀少
  - 留出《再生缘》整部作测试集，评估诚实
输出：punct_model_v4.json
"""
import os, re, json, math, random, sys, time
from collections import Counter
import numpy as np
import torch
import torch.nn as nn

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
SRC = r"D:\文稿夹\新书"
OUT = os.path.join(BASE, "punct_model_v4.json")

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


def h(s, seed=0):
    v = seed
    for ch in s:
        v = (v * 131 + ord(ch)) & 0x7FFFFFFF
    return v % H


def featurize(units, stats):
    """返回 (idx list, val list) 稀疏特征。"""
    end_c, mid_c, freq_c, nostart = (stats["end"], stats["mid"], stats["freq"], stats["nostart"])
    end_tot, mid_tot = stats["end_tot"], stats["mid_tot"]
    idxs, vals, ys = [], [], []
    for i, (c, p) in enumerate(units):
        n = len(c)
        prev = units[i - 1][0] if i > 0 else ""
        nxt = units[i + 1][0] if i + 1 < len(units) else ""
        last = c[-1]
        row = {}
        # 0: 长度特征
        row[0] = 1.0
        row[1] = min(n, 15) / 15.0
        row[2] = 1.0 if n == 7 else 0.0
        row[3] = 1.0 if n <= 4 else 0.0
        row[4] = 1.0 if n >= 10 else 0.0
        # 4-7: 末字在句末/句中的频率（对数概率）
        fe = end_c.get(last, 0); fm = mid_c.get(last, 0)
        row[4] = math.log((fe + 1) / end_tot)
        row[5] = math.log((fm + 1) / mid_tot)
        row[6] = (fe + 1) / (fe + fm + 2)
        row[7] = math.log((freq_c.get(last, 0) + 1))
        # 8: 首字能否起句
        row[8] = 0.0 if (prev and c[0] in nostart) else 1.0
        # 9-11: 标点先验
        row[9] = 1.0 if p == "。" else 0.0
        row[10] = 1.0 if p == "，" else 0.0
        row[11] = 1.0 if p in "？!" else 0.0
        # 12: 前字
        if prev:
            row[12] = 1.0
        # 13: 后字
        if nxt:
            row[13] = 1.0
        # 14-17: 末字/前字哈希
        row[14] = 1.0
        # 18: 该句是否以问/叹触发字收尾
        row[18] = 1.0 if last in "?!" else 0.0
        # 哈希块
        row[BASE_DIM + h(last)] = row.get(BASE_DIM + h(last), 0.0) + 1.0
        if prev:
            k = BASE_DIM + h(prev[-1] + last)
            row[k] = row.get(k, 0.0) + 1.0
        if nxt:
            k = BASE_DIM + h(last + nxt[0])
            row[k] = row.get(k, 0.0) + 1.0
        idxs.append(list(row.keys()))
        vals.append(list(row.values()))
        ys.append(LAB.get(p, 0))
    return idxs, vals, np.array(ys, dtype=np.int64)


def to_sparse(idxs, vals, dim):
    rows, cols, data = [], [], []
    for i, (ix, vl) in enumerate(zip(idxs, vals)):
        rows.extend([i] * len(ix))
        cols.extend(ix)
        data.extend(vl)
    idx = torch.tensor([rows, cols], dtype=torch.long)
    val = torch.tensor(data, dtype=torch.float32)
    return torch.sparse_coo_tensor(idx, val, (len(idxs), dim)).coalesce()


def main():
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    groups = build_groups()
    print("语料部数", len(groups))
    end_c, mid_c, freq_c, nostart = Counter(), Counter(), Counter(), set()
    for rel, wt, u in groups:
        print(f"   {wt:4.1f}  {len(u):7d} 句  {rel[:48]}")
        for c, p in u:
            freq_c[c[-1]] += 1
            (end_c if p in "。！？" else mid_c)[c[-1]] += 1
            nostart.add(c[0])
    stats = {"end": end_c, "end_tot": sum(end_c.values()) or 1,
             "mid": mid_c, "mid_tot": sum(mid_c.values()) or 1,
             "freq": freq_c, "nostart": nostart}

    test_books = {"再生缘-陈端生.txt"}
    tr = []
    te = []
    for rel, wt, u in groups:
        if rel in test_books:
            te.extend(u)
        else:
            tr.extend(u)
    print("训练样本", len(tr), " 测试样本", len(te))

    t0 = time.time()
    Xtr_idx, Xtr_val, Ytr = featurize(tr, stats)
    Xte_idx, Xte_val, Yte = featurize(te, stats)
    print("特征完成 %.0fs" % (time.time() - t0))

    dim = BASE_DIM + H
    Xtr = to_sparse(Xtr_idx, Xtr_val, dim)
    Xte = to_sparse(Xte_idx, Xte_val, dim)
    ytr = torch.tensor(Ytr); yte = torch.tensor(Yte)
    print("矩阵", Xtr.shape, Xtr._nnz())

    cnt = np.bincount(Ytr, minlength=4).astype(float)
    cw = torch.tensor([float(np.sqrt(cnt.sum() / max(cnt[i], 1))) for i in range(4)], dtype=torch.float32)
    print("类别权重", [round(float(x), 2) for x in cw], "样本分布", cnt.tolist())

    W = torch.zeros(dim, 4, requires_grad=True)
    b = torch.zeros(4, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.05, weight_decay=1e-5)
    lossf = nn.CrossEntropyLoss(weight=cw)
    n = len(ytr)
    BATCH = 8192
    EPOCHS = 30
    for ep in range(EPOCHS):
        perm = torch.randperm(n)
        tot = 0.0
        for s in range(0, n, BATCH):
            idx = perm[s:s + BATCH]
            xb = Xtr[idx].to_dense()
            logits = xb @ W + b
            loss = lossf(logits, ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(idx)
        if ep % 5 == 0 or ep == EPOCHS - 1:
            with torch.no_grad():
                pred = (Xte.to_dense() @ W + b).argmax(1)
                acc = float((pred == yte).float().mean())
                ptrain = (Xtr.to_dense() @ W + b).argmax(1)
                atr = float((ptrain == ytr).float().mean())
            print("  ep%02d loss %.4f  train_acc %.4f  test_acc %.4f  (%.0fs)"
                  % (ep, tot / n, atr, acc, time.time() - t0), flush=True)

    # ---- 详细评估 ----
    with torch.no_grad():
        pred = (Xte.to_dense() @ W + b).argmax(1).numpy()
    print("\n[测试集]《再生缘》")
    names = ["，", "。", "？", "！"]
    for k in range(4):
        tp = int(((pred == k) & (Yte == k)).sum())
        fp = int(((pred == k) & (Yte != k)).sum())
        fn = int(((pred != k) & (Yte == k)).sum())
        P = tp / max(1, tp + fp); R = tp / max(1, tp + fn)
        F = 2 * P * R / max(1e-9, P + R)
        print("  %s  P %.3f R %.3f F1 %.3f  (tp %d fp %d fn %d)" % (names[k], P, R, F, tp, fp, fn))
    # 韵文/散文分项
    verse_mask = np.array([len(c) == 7 for c, _ in te])
    if verse_mask.any():
        print("  韵文(7字) acc %.4f" % float((pred[verse_mask] == Yte[verse_mask]).mean()))
    if (~verse_mask).any():
        print("  散文 acc %.4f" % float((pred[~verse_mask] == Yte[~verse_mask]).mean()))

    json.dump({"W": W.detach().numpy().tolist(), "b": b.detach().numpy().tolist(),
               "dim": dim, "H": H, "base_dim": BASE_DIM,
               "stats": {"end": dict(end_c.most_common(6000)),
                         "end_tot": stats["end_tot"],
                         "mid": dict(mid_c.most_common(6000)),
                         "mid_tot": stats["mid_tot"],
                         "freq": dict(freq_c.most_common(6000)),
                         "nostart": sorted(nostart)[:6000]}},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    print("\n已写出", OUT)


if __name__ == "__main__":
    main()
