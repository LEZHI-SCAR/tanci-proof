# -*- coding: utf-8 -*-
"""诊断：p9 在弹词评测集上「过度断句」的根因定位。

现象（上一轮实测）
------------------
  evalA_jj  模型均句 5.74 / 金标均句 7.17
  evalB_98  模型均句 5.01 / 金标均句 7.32
  evalD     模型均句 4.87 / 金标均句 7.74
  推理侧 none_veto >= 0.20 完全不触发（p9 的 p(NONE) 极低），
  ==> 无法靠推理阈值压制，必须回到训练侧。

三条可能原因
------------
  H1 各源句界密度不一致：base 源句界稀、韵句源句界密（7字一句），
     混合后模型学到一个「折中」的断句粒度。
  H2 韵句源的**标签对齐**有 off-by-one 或系统性偏移，模型学到的是
     「比真正句界早一个字/晚一个字」的位置。
  H3 韵句源的「句界」其实是把 7 字韵句的**全部**标点都标了，
     而原文里一行 4 句 = 28 字 = 半叶一列，边界处另有版式空格，
     被 tokenize 吃掉了，导致某些位置被迫标 0。

本脚本按源逐个测：
  * 句界密度（句界数 / 汉字数）
  * 相邻句界间隔分布（应集中在 7）
  * 标签对齐检查：句界前后 7 字窗口是否与原文的 7 字韵句单元对齐
  * 混合后的合成密度 vs 目标域密度
"""
import os
import re
import sys
import json
import glob
import collections

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
HAN = re.compile(r"[一-鿿]")
NAMES = {0: "NONE", 1: "，", 2: "。", 3: "？", 4: "！"}


def load_npz(path):
    z = np.load(path, allow_pickle=True)
    if "x" in z.files and "y" in z.files:
        return z["x"], z["y"]
    if "train_x" in z.files and "train_y" in z.files:
        return z["train_x"], z["train_y"]
    raise KeyError(path)


def inv_vocab(path):
    v = json.load(open(path, encoding="utf-8"))
    return {int(i): c for c, i in v.items()}


def npz_text_labels(path, vocab_path=None, fold=False):
    x, y = load_npz(path)
    if vocab_path is None:
        vocab_path = path.replace(".npz", ".vocab.json")
    inv = inv_vocab(vocab_path)
    text = "".join(inv.get(int(i), "") for i in x)
    y = y.astype(np.int64)
    if fold:
        m = (y & 16) != 0
        y[m] = y[m] & 15
    return text, y


def interval_hist(y, han_mask=None):
    """相邻句界间隔分布（按汉字计）。"""
    idx = np.where(y > 0)[0]
    if len(idx) < 2:
        return {}, 0
    d = np.diff(idx)
    c = collections.Counter(d.tolist())
    top = {k: v for k, v in c.most_common(8)}
    return top, len(idx)


def analyze(name, text, y):
    han = np.array([bool(HAN.match(ch)) for ch in text])
    n_han = int(han.sum())
    n_b = int((y > 0).sum())
    print("\n--- %s ---" % name)
    print("  总字 %d  汉字 %d  句界 %d" % (len(text), n_han, n_b))
    if n_han:
        print("  句界密度 %.3f%% (每 %.2f 汉字一个句界)"
              % (100.0 * n_b / n_han, n_han / max(1, n_b)))
    # 间隔分布
    idx = np.where(y > 0)[0]
    if len(idx) > 2:
        d = np.diff(idx)
        c = collections.Counter(d.tolist())
        tot = sum(c.values())
        print("  间隔分布 top8: %s"
              % {k: "%.1f%%" % (100.0 * v / tot) for k, v in c.most_common(8)})
        # 累积：间隔<=7 的比例
        le7 = sum(v for k, v in c.items() if k <= 7) / tot
        le4 = sum(v for k, v in c.items() if k <= 4) / tot
        print("  间隔<=7 占 %.1f%%   间隔<=4 占 %.1f%%" % (100.0 * le7, 100.0 * le4))
    # 类型分布
    dc = collections.Counter(y[y > 0].tolist())
    print("  句界类型: %s"
          % {NAMES.get(k, k): "%.1f%%" % (100.0 * v / max(1, n_b))
             for k, v in sorted(dc.items())})
    # 标签对齐检查：句界前一个字符是不是原文的句末字
    # 找一个 12 字片段看看句界落点
    if len(idx) > 20:
        k = len(idx) // 2
        i = idx[k]
        print("  样例[%d]: ...%s【%s】%s..."
              % (k, text[max(0, i - 10):i], NAMES.get(y[i], y[i]),
                 text[i + 1:i + 11]))
    return {"chars": len(text), "han": n_han, "bounds": n_b,
            "density": n_b / max(1, n_han)}


def main():
    print("=" * 68)
    print("pdata9 / pdata10 各源句界密度诊断")
    print("=" * 68)

    # ---- 1. 韵句源（1998 全部 360 卷）----
    p = os.path.join(BASE, "work", "lhm_yunju_v98.npz")
    if os.path.exists(p):
        t, y = npz_text_labels(p, fold=True)
        analyze("韵句源 v98（榴花梦1998版 360卷，标签已折回）", t, y)

    # ---- 2. 韵句源（晋江）----
    p = os.path.join(BASE, "work", "lhm_yunju_jj.npz")
    if os.path.exists(p):
        t, y = npz_text_labels(p, fold=True)
        analyze("韵句源 jj（榴花梦晋江版，标签已折回）", t, y)

    # ---- 3. 再生缘陈端生精校本 ----
    p = os.path.join(BASE, "work", "zyy_chen_trad.npz")
    if os.path.exists(p):
        t, y = npz_text_labels(p)
        analyze("再生缘陈端生精校（繁体）", t, y)

    # ---- 4. pdata6 base（人工标点混合）----
    p = os.path.join(BASE, "pdata6", "train.npz")
    if os.path.exists(p):
        t, y = npz_text_labels(p, os.path.join(BASE, "pdata6", "vocab.json"))
        analyze("pdata6 base（人工标点混合语料）", t, y)

    # ---- 5. pdata9 / pdata10 合成后 ----
    for d in ("pdata9", "pdata10"):
        p = os.path.join(BASE, d, "train.npz")
        if not os.path.exists(p):
            continue
        t, y = npz_text_labels(p, os.path.join(BASE, d, "vocab.json"))
        analyze("%s 合成 train（混合后）" % d, t, y)
        meta = json.load(open(os.path.join(BASE, d, "meta.json"),
                              encoding="utf-8"))
        print("  meta: %s" % json.dumps(meta.get("sources", {}),
                                       ensure_ascii=False))

    # ---- 6. 伪标签源 ----
    pdir = os.path.join(BASE, "work", "pseudo_p9")
    fs = sorted(glob.glob(os.path.join(pdir, "*.npz")))
    if fs:
        inv = inv_vocab(os.path.join(pdir, "vocab.json"))
        txt, lab = [], []
        for f in fs:
            x, y = load_npz(f)
            if len(x) == 0:
                continue
            txt.append("".join(inv.get(int(i), "") for i in x))
            lab.append(y.astype(np.int64))
        if lab:
            t = "".join(txt)
            y = np.concatenate(lab)
            analyze("伪标签 pseudo_p9（%d 个 npz）" % len(fs), t, y)


if __name__ == "__main__":
    main()
