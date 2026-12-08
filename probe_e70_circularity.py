# -*- coding: utf-8 -*-
"""E-70 探针：验证 D-② 模型裁决是否存在**自证循环**。

疑点：
  1) v3 裁决的判据 = 「模型输出是否等于整理本正字 nc」；
  2) 而 B-full 训练集的 replace 段**标签就是整理本侧字**（= nc），
     且**位置公式与 v3 的 rp 完全相同**（a1+N+i1+t）；
  3) 冒烟实测：ft→整 0.159 vs v4→整 0.029（5.5 倍）
  ⇒ 若 ft 的高「→整」率来自**训练记忆**，则 ft 这一路的裁决是自证的。

判据：把冒烟裁决结果按「该位置在 ft 训练集的 train / val(留出) / 不在集合」
     分组，比较 ft→整 与 v4→整 的命中率。
     若 train 组的 ft→整 远高于 val 组 ⇒ 记忆效应坐实。
"""
import difflib
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import opencc

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
import build_ft_dataset as BFD  # noqa: E402

VERDICT = os.path.join(BASE, "work", "d_model_verdict.tsv")
OUT = os.path.join(BASE, "logs", "e70_circularity.json")


def build_sample_index():
    """复刻 build_ft_dataset.main() 的 samples 构造（不裁图），返回
    rec_pos → (sample_index, label) 与 train/val 划分。
    """
    rec, refs, cells_map, npages = BFD.rebuild_stream_ft()
    np_flat = open(BFD.NP_TEXT, encoding="utf-8").read()
    np_han = "".join(BFD.HAN.findall(np_flat))
    cc = opencc.OpenCC("s2t")
    np_t = cc.convert(np_han)

    u_kb = BFD.uniq4_index(rec)
    u_np = BFD.uniq4_index(np_t)
    both = set(u_kb) & set(u_np)
    chain = BFD.lis_chain([(u_kb[g], u_np[g]) for g in both])

    N, ERRRUN_MAX, GAP_MAX = BFD.N, BFD.ERRRUN_MAX, BFD.GAP_MAX
    samples = []
    for k in range(len(chain) - 1):
        (a1, b1), (a2, b2) = chain[k], chain[k + 1]
        for t in range(N):
            if a1 + t < len(rec) and b1 + t < len(np_t) and \
                    rec[a1 + t] == np_t[b1 + t]:
                samples.append((a1 + t, rec[a1 + t]))
        sd = rec[a1 + N:a2]
        ss = np_t[b1 + N:b2]
        if not sd and not ss:
            continue
        if max(len(sd), len(ss)) > GAP_MAX:
            continue
        sm = difflib.SequenceMatcher(None, sd, ss, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for t, ch in enumerate(ss[j1:j2]):
                    samples.append((a1 + N + i1 + t, ch))
            elif tag == "replace":
                L = BFD.longest_unequal_run(sd[i1:i2], ss[j1:j2]) \
                    if len(sd[i1:i2]) == len(ss[j1:j2]) else 999
                if L > ERRRUN_MAX or (len(sd[i1:i2]) != len(ss[j1:j2])
                                      and min(len(sd[i1:i2]), len(ss[j1:j2])) > 6):
                    continue
                m = min(len(sd[i1:i2]), len(ss[j1:j2]))
                for t in range(m):
                    samples.append((a1 + N + i1 + t, ss[j1 + t]))
    # train/val 划分（与 main() 完全同口径）
    order = np.random.RandomState(42).permutation(len(samples))
    n_val = int(len(order) * 0.05)
    val_set = set(order[:n_val].tolist())
    idx_of = {}
    for i, (rp, lab) in enumerate(samples):
        idx_of.setdefault(rp, (i, lab))
    return idx_of, val_set, len(samples)


def main():
    print("重建训练集样本索引（不裁图）...", flush=True)
    idx_of, val_set, n_samples = build_sample_index()
    print("样本 %d｜val 留出 %d" % (n_samples, len(val_set)), flush=True)

    rows = []
    with open(VERDICT, encoding="utf-8") as f:
        hdr = f.readline().rstrip("\n").split("\t")
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 5:
                rows.append(dict(rec_pos=int(p[0]), dc=p[1], nc=p[2],
                                 ft=p[3], v4=p[4]))
    print("裁决条目 %d" % len(rows), flush=True)

    groups = defaultdict(lambda: Counter())
    for r in rows:
        info = idx_of.get(r["rec_pos"])
        if info is None:
            g = "不在训练集"
        else:
            i, lab = info
            g = "val(留出)" if i in val_set else "train(已训)"
        c = groups[g]
        c["n"] += 1
        c["ft_np"] += (r["ft"] == r["nc"])
        c["ft_dc"] += (r["ft"] == r["dc"])
        c["v4_np"] += (r["v4"] == r["nc"])
        c["v4_dc"] += (r["v4"] == r["dc"])
        c["ft_eq_lab"] += (info is not None and r["ft"] == info[1])
        c["v4_eq_lab"] += (info is not None and r["v4"] == info[1])

    print("\n%-16s %6s %9s %9s %9s %9s %9s %9s"
          % ("分组", "n", "ft→整", "ft→刻", "v4→整", "v4→刻",
             "ft=标签", "v4=标签"))
    res = {}
    for g in ("train(已训)", "val(留出)", "不在训练集"):
        c = groups.get(g)
        if not c:
            continue
        n = max(1, c["n"])
        print("%-16s %6d %8.3f %8.3f %8.3f %8.3f %8.3f %8.3f"
              % (g, c["n"], c["ft_np"] / n, c["ft_dc"] / n,
                 c["v4_np"] / n, c["v4_dc"] / n,
                 c["ft_eq_lab"] / n, c["v4_eq_lab"] / n))
        res[g] = dict(n=c["n"], ft_np=c["ft_np"] / n, ft_dc=c["ft_dc"] / n,
                      v4_np=c["v4_np"] / n, v4_dc=c["v4_dc"] / n,
                      ft_eq_lab=c["ft_eq_lab"] / n, v4_eq_lab=c["v4_eq_lab"] / n)
    json.dump(res, open(OUT, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n-> %s" % OUT)


if __name__ == "__main__":
    main()
