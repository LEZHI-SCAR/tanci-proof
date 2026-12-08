# -*- coding: utf-8 -*-
"""阶段 B 数据集：pdata6（人工标点） + 伪标签（目标域）混合为 pdata7。

设计要点
--------
1. **伪标签只作「目标域适应」信号，不主导训练**
   人工标点语料提供**正确**的断句规律；伪标签提供目标域的**用字与字序适应**。
   两者混合，让模型既懂规矩、又不怕脏输入。

2. **低置信位置用 -100 忽略**
   pseudo_label.py 已把低置信位置写成 -100，训练时 `ignore_index=-100`
   使其不参与类型头 loss。但**边界头目前没有同步 ignore**
   （见 train_punct_bert.py 的 bnd_t = (lab_t > 0).long()），
   需用 --fix-bnd 参数修正，否则被忽略的位置会被当成「负类」教给边界头。

3. **train/test 划分**
   test 沿用 pdata6 的留出卷（《榴花梦》晋江版末 4 卷），
   金标准沿用 gold_jingdian（《筆生花》人工精校第七回）。

用法
----
    python prep_punct_pseudo_mix.py --pseudo work/pseudo --out pdata7 \
        --pseudo-frac 0.25 --total 8000000
"""
import os
import re
import sys
import json
import glob
import argparse
import collections
import random

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"


def load_npz(path):
    z = np.load(path, allow_pickle=True)
    return z["x"], z["y"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pseudo", default=os.path.join(BASE, "work", "pseudo"))
    ap.add_argument("--base", default=os.path.join(BASE, "pdata6"))
    ap.add_argument("--out", default=os.path.join(BASE, "pdata7"))
    ap.add_argument("--pseudo-frac", type=float, default=0.25,
                    help="伪标签数据在总字符数中的占比")
    ap.add_argument("--seed", type=int, default=20261030)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)

    # ---- 人工标点部分：沿用 pdata6 ----
    base = load_npz(os.path.join(args.base, "train.npz"))
    bx, by = base
    base_vocab = json.load(open(os.path.join(args.base, "vocab.json"), encoding="utf-8"))
    print("pdata6 train: %d 字" % len(bx))

    # ---- 伪标签部分 ----
    px, py = [], []
    files = sorted(glob.glob(os.path.join(args.pseudo, "*.npz")))
    if not files:
        raise SystemExit("伪标签目录为空：%s" % args.pseudo)
    for p in files:
        x, y = load_npz(p)
        # 只保留有效标签段（-100 之间的连续文本仍然有效，作为无标注上下文）
        px.append(x)
        py.append(y)
        print("   %-40s %8d 字  标点 %6d  忽略 %6d"
              % (os.path.basename(p), len(x), int((y > 0).sum()), int((y < 0).sum())))
    px = np.concatenate(px) if px else np.zeros(0, dtype=np.int32)
    py = np.concatenate(py) if py else np.zeros(0, dtype=np.int64)
    print("伪标签合计: %d 字，标点 %d" % (len(px), int((py > 0).sum())))
    pv = json.load(open(os.path.join(args.pseudo, "vocab.json"), encoding="utf-8"))

    # ---- 统一到「字符 + 标签」序列 ----
    # pdata6 的 x 用 pdata6/vocab.json 的 id；伪标签的 x 用 pseudo/vocab.json 的 id。
    # 两套 id 空间不同，混用会错位，故先各自还原成字符，再统一编码。
    inv_b = {}
    for c, i in base_vocab.items():
        inv_b.setdefault(int(i), c)
    inv_p = {}
    for c, i in pv.items():
        inv_p.setdefault(int(i), c)

    base_pairs = [(inv_b.get(int(i), ""), int(y)) for i, y in zip(bx, by)]
    pseudo_pairs = [(inv_p.get(int(i), ""), int(y)) for i, y in zip(px, py)]
    if not pseudo_pairs:
        raise SystemExit("伪标签数据为空")

    # ---- 按配比截取 ----
    n_pseudo = min(int(len(base_pairs) * args.pseudo_frac / (1 - args.pseudo_frac)),
                   len(pseudo_pairs))
    n_base = len(base_pairs) - int(len(base_pairs) * args.pseudo_frac)

    base_sel = (rng.sample(range(len(base_pairs)), n_base)
                if n_base < len(base_pairs) else list(range(len(base_pairs))))
    pseudo_sel = (rng.sample(range(len(pseudo_pairs)), n_pseudo)
                  if n_pseudo < len(pseudo_pairs) else list(range(len(pseudo_pairs))))

    # ---- 打散 ----
    # 伪标签是逐文件连续段，若直接拼接，模型会学到
    # 「前半段是人工标点、后半段是伪标签」的伪规律。故切成 512 字块后打散。
    units = []
    for i in base_sel:
        units.append(base_pairs[i])
    for i in pseudo_sel:
        units.append(pseudo_pairs[i])
    rng.shuffle(units)

    blocks = []
    buf = []
    for c, y in units:
        buf.append((c, y))
        if len(buf) >= 512:
            blocks.append(buf[:])
            buf = []
    if buf:
        blocks.append(buf)
    rng.shuffle(blocks)

    out_chars = []
    out_y = []
    for b in blocks:
        for c, y in b:
            out_chars.append(c)
            out_y.append(y)

    # 词表（重建）
    v = {"\n": 0}
    for c in out_chars:
        if c not in v:
            v[c] = len(v)
    with open(os.path.join(args.out, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(v, f, ensure_ascii=False)

    x = np.array([v.get(c, 0) for c in out_chars], dtype=np.int32)
    y = np.array(out_y, dtype=np.int64)
    np.savez_compressed(os.path.join(args.out, "train.npz"), x=x, y=y)

    # ---- test：沿用 pdata6 的留出卷，但**用新词表重新编码** ----
    # 直接拷贝 pdata6/test.npz 会出错——它的 id 属于 pdata6 的词表，
    # 而本目录的 vocab.json 已重建，id 空间不同会整体错位。
    te_path = os.path.join(BASE, "pdata6", "test.npz")
    if os.path.exists(te_path):
        tx, ty = load_npz(te_path)
        te_chars = [inv_b.get(int(i), "") for i in tx]
        te_x = np.array([v.get(c, 0) for c in te_chars], dtype=np.int32)
        np.savez_compressed(os.path.join(args.out, "test.npz"), x=te_x, y=ty)
        print("   test 复用 pdata6 留出卷: %d 字" % len(te_x))

    dist = collections.Counter(y.tolist())
    print("\n== pdata7 ==")
    print("   总字符 %d（人工 %d + 伪标签 %d）" % (len(x), n_base, n_pseudo))
    print("   有效标签 %d，忽略(-100) %d"
          % (int((y >= 0).sum()), int((y < 0).sum())))
    dist_named = {}
    for k, v_ in dist.items():
        dist_named["NONE" if k == 0 else ("IGNORE" if k < 0 else k)] = v_
    print("   标签分布: %s" % dist_named)
    meta = {"total": int(len(x)), "pseudo_frac": args.pseudo_frac,
            "pseudo_chars": int(n_pseudo), "base_chars": int(n_base),
            "labels": ["NONE", "，", "。", "？", "！"], "seed": args.seed}
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
