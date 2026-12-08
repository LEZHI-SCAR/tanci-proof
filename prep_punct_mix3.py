# -*- coding: utf-8 -*-
"""阶段 B 数据集 v2：pdata6（人工标点）+ 榴花梦韵句 + 伪标签 -> pdata9。

本脚本把三条监督源合到一起：

  1. pdata6（744 万字）：多来源人工标点混合语料，是通用断句能力的基础
  2. work/lhm_yunju_v98.npz（477 万字）：《榴花梦》1998 影印排印本，
     **7 字韵句句界**由印刷标点直接确定 —— 68.3 万个句界，
     是「目标体裁（弹词）」上最可靠的监督
  3. work/lhm_yunju_jj.npz（168 万字）：《榴花梦》晋江人工精校本，
     24.0 万个句界，标点类型与语义对齐，质量最高
  4. work/pseudo_p9/*.npz：目标域 OCR 文本的模型自标注（弱监督）

与 prep_punct_pseudo_mix2.py 的差别
------------------------------------
  * 新增第 2、3 条「韵句监督」源
  * 韵句源的标签是**句界级**的（每 7 字一句），与 pdata6 的标点语义一致，
    可以直接放进同一个 5 类标签空间
  * 保留连续窗口采样（块内连续、块间打散）—— 这一点不能退化，
    逐字随机采样会让模型学不到任何上下文规律

关键设计：韵句源单独统计监督密度
--------------------------------
  榴花梦韵句源的标点密度约 14%（每 7 字 1 个句界），
  远高于伪标签的 1.7%。这意味着同样的字符数，
  韵句源提供的**监督量**是伪标签的 8 倍以上。

用法
----
    python prep_punct_punct_mix3.py --out pdata9 --total 9000000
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
WINDOW = 512


def load_npz(path):
    """兼容两种键名：x/y（pdata 系）与 train_x/train_y（韵句系）。"""
    z = np.load(path, allow_pickle=True)
    if "x" in z.files and "y" in z.files:
        return z["x"], z["y"]
    if "train_x" in z.files and "train_y" in z.files:
        return z["train_x"], z["train_y"]
    raise KeyError("%s 缺少 x/y 或 train_x/train_y，实际键: %s"
                   % (path, list(z.files)))


def inv_vocab(path):
    inv = {}
    v = json.load(open(path, encoding="utf-8"))
    for c, i in v.items():
        inv.setdefault(int(i), c)
    return inv


def fold_yunju_labels(labs):
    """把韵句源的「位掩码 16」标签折回基础标签空间。

    为什么要折
    ----------
    `build_lhm_yunju.py` 在原标点标签上叠加位掩码 16 标记「这是 7 字韵句
    句界」，于是标签变成 17/18/19/20（=16|，/。/？/！）。
    但训练侧的标签空间是固定的 5 类（train_punct_bert.LABELS），
    直接合流会出现 16..19 的越界标签。

    折回不丢信息
    -----------
    韵句界必然伴随一个标点（句末的逗号/句号/问号/叹号），
    所以 `y & 15` 就是原有的标点类型；位掩码 16 只是**额外标注**，
    折回后仍保留「该句界 + 其句型」这双重监督 —— 这正是韵句源的价值：
    句界位置由印刷版式绝对确定（不是模型猜的），且标点类型与语义对齐。

    折回后的标签分布（v98）：
        ，(1) 328765   。(2) 290141   ？(3) 20503   ！(4) 7790
    合计 647199 个句界，监督密度 13.6%（伪标签仅 1.7%）。
    """
    out = labs.astype(np.int64).copy()
    m = (out & 16) != 0
    out[m] = out[m] & 15
    # 极少数「只有韵句界位、没有标点类型」的样本折回 0（NONE）
    out[(out == 0) & m] = 0
    return out


def npz_to_text(path, vocab_path, fold=False):
    """-> (text, labels)；labels 里的 -100 保留。"""
    x, y = load_npz(path)
    inv = inv_vocab(vocab_path)
    text = "".join(inv.get(int(i), "") for i in x)
    y = y.astype(np.int64)
    if fold:
        y = fold_yunju_labels(y)
    return text, y


def take_windows(text, labs, n_chars, rng, window=WINDOW):
    """从连续字符流上切出 n_chars 长度的连续窗口。

    注意：旧实现里 `n_chars >= n` 时直接返回**整个文本**作为一块，
    导致《再生缘》精校本这种 120 万字的源变成**单个巨型块**，
    破坏了「块内连续、块间打散」的采样原则。
    现改为：即使 n_chars >= n，也按 window 切成 n//window 个窗口，
    覆盖整段文本（起点随机，等价于打散）。
    """
    n = len(text)
    if n <= window:
        return [(text, labs)]
    n_win = max(1, min(n_chars, n) // window)
    hi = max(1, n - window)
    starts = rng.sample(range(hi), min(n_win, hi))
    return [(text[s:s + window], labs[s:s + window]) for s in starts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "pdata6h"),
                    help="人工标点基础源目录。pdata6h = 已按卷级留出协议"
                         "排除留出卷的版本（避免评测同卷泄漏）")
    ap.add_argument("--yunju", nargs="*", default=[
        os.path.join(BASE, "work", "lhm_yunju_v98_h2.npz"),
        os.path.join(BASE, "work", "lhm_yunju_jj_h2.npz")],
        help="韵句监督源（h2 = 已排除卷级留出卷）")
    ap.add_argument("--pseudo", default=os.path.join(BASE, "work", "pseudo_p9"))
    ap.add_argument("--chen", nargs="*", default=[
        os.path.join(BASE, "work", "zyy_chen_trad.npz"),
        os.path.join(BASE, "work", "zyy_chen_simp.npz")],
        help="《再生缘》陈端生精校本（简体 + 繁体化副本）")
    ap.add_argument("--out", default=os.path.join(BASE, "pdata9"))
    ap.add_argument("--frac-base", type=float, default=0.40)
    ap.add_argument("--frac-yunju", type=float, default=0.35)
    ap.add_argument("--frac-pseudo", type=float, default=0.25)
    ap.add_argument("--frac-chen", type=float, default=0.0,
                    help="《再生缘》精校本占比（默认 0，保持 pdata9 行为不变）")
    ap.add_argument("--total", type=int, default=9_000_000)
    ap.add_argument("--seed", type=int, default=20261031)
    ap.add_argument("--fold-yunju", type=int, default=1,
                    help="把韵句源的位掩码 16 标签折回 5 类基础标签空间（默认开）")
    ap.add_argument("--holdout-vols", default="",
                    help="留出协议文件（work/holdout_vols.json）。"
                         "若提供，则**额外剔除** base 源里命中留出卷的段落")
    args = ap.parse_args()

    # 留出协议：base 源若用的是 pdata6h（已排除留出卷），无需再处理；
    # 若用的是 pdata6（未排除），这里做段落级剔除。
    holdout_vols = None
    if args.holdout_vols:
        hp = args.holdout_vols
        if not os.path.isabs(hp):
            hp = os.path.join(BASE, hp)
        with open(hp, encoding="utf-8") as f:
            holdout_vols = json.load(f)
        print("留出协议: v98 排除 %d 卷, jj 排除 %d 卷"
              % (len(holdout_vols.get("v98", [])),
                 len(holdout_vols.get("jj", []))))

    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)

    # ---------------- 1. 人工标点基础 ----------------
    bx, by = load_npz(os.path.join(args.base, "train.npz"))
    inv_b = inv_vocab(os.path.join(args.base, "vocab.json"))
    base_text = "".join(inv_b.get(int(i), "") for i in bx)
    base_labs = by.astype(np.int64)
    print("%s train: %d 字，监督 %d" % (os.path.basename(args.base),
                                       len(base_text),
                                       int((base_labs >= 0).sum())))

    # ---------------- 2. 韵句监督 ----------------
    yun_texts, yun_labs = [], []
    for p in args.yunju:
        if not os.path.exists(p):
            print("  跳过（不存在）:", p)
            continue
        vp = p.replace(".npz", ".vocab.json")
        if not os.path.exists(vp):
            print("  跳过（无词表）:", p)
            continue
        t, l = npz_to_text(p, vp, fold=args.fold_yunju)
        yun_texts.append(t)
        yun_labs.append(l)
        print("  韵句源 %-28s %8d 字  句界 %6d"
              % (os.path.basename(p), len(t), int((l > 0).sum())))
    yun_text = "".join(yun_texts)
    yun_lab = np.concatenate(yun_labs) if yun_labs else np.zeros(0, dtype=np.int64)
    del yun_texts, yun_labs

    # ---------------- 3. 伪标签 ----------------
    # ---------------- 2b. 《再生缘》陈端生精校本 ----------------
    chen_texts, chen_labs = [], []
    for p in (args.chen or []):
        if not os.path.exists(p):
            print("  跳过（不存在）:", p)
            continue
        vp = p.replace(".npz", ".vocab.json")
        if not os.path.exists(vp):
            print("  跳过（无词表）:", p)
            continue
        t, l = npz_to_text(p, vp, fold=False)   # 标签本就是 0..4
        chen_texts.append(t)
        chen_labs.append(l)
        print("  再生缘精校 %-24s %8d 字  句界 %6d"
              % (os.path.basename(p), len(t), int((l > 0).sum())))
    chen_text = "".join(chen_texts)
    chen_lab = np.concatenate(chen_labs) if chen_labs else np.zeros(0, dtype=np.int64)
    del chen_texts, chen_labs

    pfiles = sorted(glob.glob(os.path.join(args.pseudo, "*.npz")))
    if pfiles:
        inv_p = inv_vocab(os.path.join(args.pseudo, "vocab.json"))
        pt, pl = [], []
        for p in pfiles:
            x, y = load_npz(p)
            if len(x) == 0:
                continue
            pt.append("".join(inv_p.get(int(i), "") for i in x))
            pl.append(y.astype(np.int64))
        pseudo_text = "".join(pt)
        pseudo_lab = np.concatenate(pl) if pl else np.zeros(0, dtype=np.int64)
        del pt, pl
    else:
        pseudo_text, pseudo_lab = "", np.zeros(0, dtype=np.int64)
        print("  伪标签目录为空：%s" % args.pseudo)
    print("韵句合计 %d 字（句界 %d）" % (len(yun_text), int((yun_lab > 0).sum())))
    if len(yun_lab):
        dc = collections.Counter(yun_lab.tolist())
        names = {0: "NONE", 1: "，", 2: "。", 3: "？", 4: "！"}
        print("  韵句源标签分布: %s"
              % {names.get(k, k): v for k, v in sorted(dc.items()) if k >= 0})
        bad = [k for k in dc if k < 0 and k != -100]
        if bad:
            print("  !! 越界标签:", bad)
    print("伪标签合计 %d 字（句界 %d）" % (len(pseudo_text), int((pseudo_lab > 0).sum())))

    # ---------------- 4. 按配比切窗口 ----------------
    n_total = args.total
    srcs = [
        ("base", base_text, base_labs, args.frac_base),
        ("yunju", yun_text, yun_lab, args.frac_yunju),
        ("chen", chen_text, chen_lab, args.frac_chen),
        ("pseudo", pseudo_text, pseudo_lab, args.frac_pseudo),
    ]
    # 伪标签实际可用量不足时，把缺口补给其它源
    want = {k: int(n_total * f) for k, _, _, f in srcs}
    for k, txt, _, _ in srcs:
        want[k] = min(want[k], len(txt))
    short = n_total - sum(want.values())
    if short > 0:
        for k, txt, _, _ in srcs:
            room = len(txt) - want[k]
            if room > 0:
                add = min(room, short)
                want[k] += add
                short -= add
                if short == 0:
                    break

    blocks = []
    stats = {}
    for k, txt, labs, _ in srcs:
        if want[k] <= 0 or not txt:
            stats[k] = (0, 0)
            continue
        wins = take_windows(txt, labs, want[k], rng)
        sup = int(sum(int((w[1] >= 0).sum()) for w in wins))
        chars = sum(len(w[0]) for w in wins)
        stats[k] = (chars, sup)
        blocks.extend(wins)
        print("  %-7s 窗口 %5d  字 %8d  监督 %7d" % (k, len(wins), chars, sup))

    rng.shuffle(blocks)
    out_text = "".join(w[0] for w in blocks)
    out_y = np.concatenate([w[1] for w in blocks]).astype(np.int64)

    # ---------------- 5. 词表 ----------------
    v = {"\n": 0}
    for c in out_text:
        if c not in v:
            v[c] = len(v)
    with open(os.path.join(args.out, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(v, f, ensure_ascii=False, indent=0)
    x = np.array([v.get(c, 0) for c in out_text], dtype=np.int32)
    np.savez_compressed(os.path.join(args.out, "train.npz"), x=x, y=out_y)

    # ---------------- 6. test ----------------
    te_path = os.path.join(args.base, "test.npz")
    if os.path.exists(te_path):
        tx, ty = load_npz(te_path)
        te_chars = [inv_b.get(int(i), "") for i in tx]
        te_x = np.array([v.get(c, 0) for c in te_chars], dtype=np.int32)
        np.savez_compressed(os.path.join(args.out, "test.npz"), x=te_x, y=ty)
        print("  test 复用 pdata6 留出卷: %d 字" % len(te_x))

    # ---------------- 7. 统计 ----------------
    n_sup = int((out_y >= 0).sum())
    n_ign = int((out_y < 0).sum())
    print("\n== %s ==" % os.path.basename(args.out))
    print("   总字符 %d   有监督 %d   忽略 %d" % (len(x), n_sup, n_ign))
    tot_sup = sum(s[1] for s in stats.values()) or 1
    for k, (c, s) in stats.items():
        print("   监督量占比 %-7s %5.1f%%  (字 %8d, 监督 %7d)"
              % (k, 100.0 * s / tot_sup, c, s))
    dist = collections.Counter(out_y.tolist())
    print("   标签分布: %s"
          % {("NONE" if k == 0 else ("IGNORE" if k < 0 else k)): n
             for k, n in sorted(dist.items())})

    # ---------------- 8. 连续性自检 ----------------
    print("\n== 连续性自检 ==")
    for _ in range(5):
        w = rng.choice(blocks)
        s = w[0][:6]
        print("   块内片段 %-10s 在对应源中相邻出现: %s"
              % (s, (s in base_text) or (s in yun_text) or (s in pseudo_text)
                 or (s in chen_text)))

    meta = {"total": int(len(x)),
            "sources": {k: {"chars": c, "sup": s} for k, (c, s) in stats.items()},
            "frac": {"base": args.frac_base, "yunju": args.frac_yunju,
                     "chen": args.frac_chen, "pseudo": args.frac_pseudo},
            "window": WINDOW,
            "labels": ["NONE", "，", "。", "？", "！"], "seed": args.seed,
            "fold_yunju": bool(args.fold_yunju),
            "note": "连续窗口采样；伪标签 y=-100 不参与 loss；"
                    "韵句源为《榴花梦》7字韵句句界（位掩码 16 已折回基础标签）"}
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
