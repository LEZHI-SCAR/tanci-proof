# -*- coding: utf-8 -*-
"""阶段 B 数据集：pdata6（人工标点） + 伪标签（目标域）混合为 pdata8。

本脚本是 prep_punct_pseudo_mix.py 的**修正版**，修掉了一个致命 bug。

致命 bug：逐字随机采样打散序列
--------------------------------
原版这样取人工标点部分：

    base_sel = rng.sample(range(len(base_pairs)), n_base)   # 逐个字随机抽
    ...
    units = [base_pairs[i] for i in base_sel]
    rng.shuffle(units)
    buf = []
    for c, y in units:
        buf.append((c, y))
        if len(buf) >= 512:
            blocks.append(buf[:])        # 所谓「512 字块」
            buf = []

docstring 写的是「切成 512 字块后打散」，但代码实际上是把**单个字**
随机抽出来再凑成 512 的堆。结果是：块内相邻两个字之间**毫无语言关系**，
标签也失去了上下文。模型在这种数据上只能学到「标点的一元分布」，
学不到任何断句规律 —— 训练不报错、loss 也在降，但学到的东西是废的。

修正
----
按**连续窗口**取样：
  * 人工标点段：从 pdata6 的字符流上按随机起点切连续窗口
  * 伪标签段：从每个伪标签 npz 的连续文本上按随机起点切连续窗口
  * 窗口整体打散（block 级 shuffle），但块内保持连续

这样「先打散、后成块」的顺序才成立：块内是真实语言序列，
块与块之间是随机的，模型既学得到上下文规律，又学不到
「前半人工、后半伪标签」这种伪边界。

伪标签监督密度
--------------
work/pseudo_p8 的 y 里只有高置信标点位置 >=1，其余全是 -100：
    12519480 字 -> 采纳伪标签 1613648 (12.9%)，忽略 10905832 (87.1%)
即约每 7.6 字才有一个被采纳的句界（弹词七言一句一逗的密度，符合预期）。

所以伪标签块里约 87% 的位置不参与 loss，只是上下文。
这意味着「伪标签占多少字符」不等于「伪标签占多少监督量」：
    监督占比 ≈ pseudo_frac * 0.129 / (1 - pseudo_frac + pseudo_frac * 0.129)
本脚本会把这个口径打印出来，避免误判。

用法
----
    python prep_punct_pseudo_mix2.py --pseudo work/pseudo_p8 --out pdata8 \
        --pseudo-frac 0.30 --total 8000000
"""
import config_paths as _cfg
import os
import re
import sys
import json
import glob
import random
import argparse
import collections

import numpy as np

BASE = _cfg.BASE
WINDOW = 512          # 连续窗口长度（块内保持真实语言序列）


def load_npz(path):
    z = np.load(path, allow_pickle=True)
    return z["x"], z["y"]


def inv_vocab(path):
    inv = {}
    v = json.load(open(path, encoding="utf-8"))
    for c, i in v.items():
        inv.setdefault(int(i), c)
    return inv


def take_windows(text, labs, n_chars, rng, window=WINDOW):
    """从连续字符流上切出 n_chars 长度的**连续窗口**。

    text : 整段字符（str）
    labs : 与 text 等长的标签数组（np.int64，-100 表示忽略）

    返回 [窗口列表]，每个窗口是 (子串, 标签切片)。
    关键：窗口连续，块内保持真实语言顺序。
    """
    n = len(text)
    if n_chars >= n:
        return [(text, labs)]
    n_win = max(1, n_chars // window)
    hi = max(1, n - window)
    starts = rng.sample(range(hi), min(n_win, hi))
    return [(text[s:s + window], labs[s:s + window]) for s in starts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pseudo", default=os.path.join(BASE, "work", "pseudo_p8"))
    ap.add_argument("--base", default=os.path.join(BASE, "pdata6"))
    ap.add_argument("--out", default=os.path.join(BASE, "pdata8"))
    ap.add_argument("--pseudo-frac", type=float, default=0.30,
                    help="伪标签数据在总字符数中的占比")
    ap.add_argument("--total", type=int, default=8_000_000,
                    help="输出总字符数（默认与 pdata6 持平）")
    ap.add_argument("--seed", type=int, default=20261030)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)

    # ---------------- 人工标点部分 ----------------
    bx, by = load_npz(os.path.join(args.base, "train.npz"))
    inv_b = inv_vocab(os.path.join(args.base, "vocab.json"))
    # 用整串 + 标签数组承载，避免 700 万个 tuple 的内存开销
    base_text = "".join(inv_b.get(int(i), "") for i in bx)
    base_labs = by.astype(np.int64)
    print("pdata6 train: %d 字" % len(base_text))

    # ---------------- 伪标签部分 ----------------
    files = sorted(glob.glob(os.path.join(args.pseudo, "*.npz")))
    if not files:
        raise SystemExit("伪标签目录为空：%s" % args.pseudo)
    inv_p = inv_vocab(os.path.join(args.pseudo, "vocab.json"))

    ptexts, plabs = [], []
    p_files = 0
    for p in files:
        x, y = load_npz(p)
        if len(x) == 0:
            continue
        ptexts.append("".join(inv_p.get(int(i), "") for i in x))
        plabs.append(y.astype(np.int64))
        p_files += 1
        print("   %-40s %8d 字  标点 %6d  忽略 %6d"
              % (os.path.basename(p), len(x), int((y > 0).sum()), int((y < 0).sum())))
    pseudo_text = "".join(ptexts)
    pseudo_labs = np.concatenate(plabs) if plabs else np.zeros(0, dtype=np.int64)
    del ptexts, plabs
    n_pseudo_lbl = int((pseudo_labs > 0).sum())
    print("伪标签合计: %d 字（%d 文件），标点 %d"
          % (len(pseudo_text), p_files, n_pseudo_lbl))

    # ---------------- 按配比切连续窗口 ----------------
    n_total = args.total
    n_pseudo_target = min(int(n_total * args.pseudo_frac), len(pseudo_text))
    n_base_target = min(n_total - n_pseudo_target, len(base_text))

    base_wins = take_windows(base_text, base_labs, n_base_target, rng)
    pseudo_wins = take_windows(pseudo_text, pseudo_labs, n_pseudo_target, rng)
    del pseudo_text, pseudo_labs
    n_base_chars = sum(len(w[0]) for w in base_wins)
    n_pseudo_chars = sum(len(w[0]) for w in pseudo_wins)
    print("   人工块 %d（%d 字） / 伪标签块 %d（%d 字）"
          % (len(base_wins), n_base_chars, len(pseudo_wins), n_pseudo_chars))

    # ---------------- 块级打散 ----------------
    # 块内连续、块间随机：既保留上下文规律，又去掉「人工在前、伪标签在后」
    # 这种可被模型利用的伪边界。
    blocks = base_wins + pseudo_wins
    rng.shuffle(blocks)

    out_text = "".join(w[0] for w in blocks)
    out_y = np.concatenate([w[1] for w in blocks]).astype(np.int64)

    # ---------------- 词表（重建） ----------------
    v = {"\n": 0}
    for c in out_text:
        if c not in v:
            v[c] = len(v)
    with open(os.path.join(args.out, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(v, f, ensure_ascii=False, indent=0)

    x = np.array([v.get(c, 0) for c in out_text], dtype=np.int32)
    y = out_y
    np.savez_compressed(os.path.join(args.out, "train.npz"), x=x, y=y)

    # ---------------- test：沿用 pdata6 的留出卷，用新词表重编码 ----------------
    te_path = os.path.join(args.base, "test.npz")
    if os.path.exists(te_path):
        tx, ty = load_npz(te_path)
        te_chars = [inv_b.get(int(i), "") for i in tx]
        te_x = np.array([v.get(c, 0) for c in te_chars], dtype=np.int32)
        np.savez_compressed(os.path.join(args.out, "test.npz"), x=te_x, y=ty)
        print("   test 复用 pdata6 留出卷: %d 字" % len(te_x))

    # ---------------- 自检与统计 ----------------
    n_sup = int((y >= 0).sum())
    n_ign = int((y < 0).sum())
    base_sup = int(sum(int((w[1] >= 0).sum()) for w in base_wins))
    pseudo_sup = int(sum(int((w[1] >= 0).sum()) for w in pseudo_wins))
    print("\n== %s ==" % os.path.basename(args.out))
    print("   总字符 %d（人工 %d + 伪标签 %d）" % (len(x), n_base_chars, n_pseudo_chars))
    print("   有监督 %d（人工 %d + 伪标签 %d）  忽略 %d"
          % (n_sup, base_sup, pseudo_sup, n_ign))
    print("   监督量口径：人工 %.1f%% / 伪标签 %.1f%%"
          % (100.0 * base_sup / max(1, n_sup), 100.0 * pseudo_sup / max(1, n_sup)))
    dist = collections.Counter(y.tolist())
    print("   标签分布: %s"
          % {("NONE" if k == 0 else ("IGNORE" if k < 0 else k)): v_
             for k, v_ in sorted(dist.items())})

    # ---------------- 连续性自检（防回归） ----------------
    # 随机抽 5 个人工块，检查块内片段确实能在原文中找到相邻出现。
    print("\n== 连续性自检 ==")
    for _ in range(5):
        w = rng.choice(base_wins)
        s = w[0][:6]
        print("   %-10s 人工块内片段在原文中相邻: %s" % (s, s in base_text))

    meta = {"total": int(len(x)),
            "base_chars": int(n_base_chars),
            "pseudo_chars": int(n_pseudo_chars),
            "base_sup": int(base_sup), "pseudo_sup": int(pseudo_sup),
            "pseudo_frac": args.pseudo_frac, "window": WINDOW,
            "labels": ["NONE", "，", "。", "？", "！"], "seed": args.seed,
            "note": "连续窗口采样；伪标签 y=-100 表示不参与 loss"}
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
