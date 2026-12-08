# -*- coding: utf-8 -*-
"""核实评测集与训练源的重叠（统一简体口径，支持多种 npz 格式）。

为什么必须统一口径
------------------
韵句源在构建时做了 opencc **s2t**（简→繁），
而评测集多来自原始 txt（简体）。
若直接做子串匹配，同一段文字因字形不同必然匹配不上 ——
上一轮就是这样**误判 evalA_jj / evalB_98 为「无泄漏」**，
实际上它们是**同卷泄漏**（卷 108~126 / 357~360 全在训练源里）。

本脚本把所有文本统一转简体后再比对，并支持三种 npz 布局：
  A) chars + y                       （跨源迁移格式）
  B) train_x/test_y + .vocab.json    （本机构建格式）
  C) train_x + .npz.vocab.json       （留出卷格式）
"""
import config_paths as _cfg
import os
import re
import json
import argparse

import numpy as np
import opencc

BASE = _cfg.BASE
HAN = re.compile(r"[一-鿿]")
_t2s = opencc.OpenCC("t2s")


def t2s(s):
    return _t2s.convert(s)


def han(s):
    return "".join(HAN.findall(s))


def find_vocab(p):
    cands = [p.replace(".npz", ".vocab.json"),
             p + ".vocab.json",
             os.path.join(os.path.dirname(p),
                          os.path.basename(p).replace(".npz", ".vocab.json"))]
    # pdata6h/train.npz -> pdata6h/vocab.json
    d = os.path.dirname(p)
    if os.path.basename(d):
        cands.append(os.path.join(d, "vocab.json"))
    for cand in cands:
        if os.path.exists(cand):
            return cand
    return None


def load_text(p, prefer="auto"):
    """取评测集/源的主文本。返回 None 表示读不到。

    prefer
        "test"  优先 test_x（评测集的测试段）
        "train" 优先 train_x（训练源的全量）
        "auto"  取**最长**的非空段（训练源 train_x 通常远长于 test_x）
    """
    d = np.load(p, allow_pickle=True)
    if "chars" in d.files:
        return "".join(str(x) for x in d["chars"].tolist())
    vp = find_vocab(p)
    if not vp:
        return None
    v = json.load(open(vp, encoding="utf-8"))
    inv = {i: c for c, i in v.items()}

    def dec(k):
        if k in d.files and len(d[k]):
            return "".join(inv.get(int(i), "") for i in d[k])
        return ""

    if prefer == "test":
        for k in ("test_x", "train_x", "x"):
            t = dec(k)
            if t:
                return t
    elif prefer == "train":
        for k in ("train_x", "x", "test_x"):
            t = dec(k)
            if t:
                return t
    else:
        cands = [(len(dec(k)), dec(k)) for k in ("test_x", "train_x", "x")]
        cands = [c for c in cands if c[0] > 0]
        if cands:
            return max(cands)[1]
    return None


def probe_hit(test_t, train_t, win=30, step=200):
    """采样窗口命中率。"""
    n = hit = 0
    for k in range(0, max(1, len(test_t) - win), step):
        p = test_t[k:k + win]
        if len(p) < win:
            break
        n += 1
        if p in train_t:
            hit += 1
    return hit, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals", default="evalA2_jjhold,evalB2_98hold,"
                                      "evalG_chen_simp,evalG_chen_trad,"
                                      "evalE_gold,evalD_consistent")
    ap.add_argument("--srcs", default="work/lhm_yunju_v98_ho.npz,"
                                      "work/lhm_yunju_jj_ho.npz,"
                                      "work/zyy_chen_simp.npz,"
                                      "work/zyy_chen_trad.npz,"
                                      "pdata6/train.npz")
    args = ap.parse_args()

    print("=" * 74)
    print("评测集 x 训练源 重叠核实（统一简体口径）")
    print("=" * 74)

    srcs = {}
    for sp in args.srcs.split(","):
        sp = sp.strip()
        if not sp:
            continue
        p = sp if os.path.isabs(sp) else os.path.join(BASE, sp)
        if not os.path.exists(p):
            print("  [缺失] %s" % sp)
            continue
        t = load_text(p, prefer="train")
        if t is None:
            print("  [无词表] %s" % sp)
            continue
        key = os.path.basename(sp).replace(".npz", "")
        srcs[key] = han(t2s(t))
        print("  源 %-22s %8d 汉字" % (key, len(srcs[key])))

    print()
    print("%-18s %-22s %9s %8s" % ("评测集", "训练源", "重叠率", "探针数"))
    print("-" * 74)
    verdicts = {}
    for ev in [e.strip() for e in args.evals.split(",") if e.strip()]:
        p = os.path.join(BASE, "work", ev + ".npz")
        if not os.path.exists(p):
            print("%-18s [缺失]" % ev)
            continue
        # 评测集：优先 test_x（build_eval_lhm 建的都把留出段放 test_x）
        t = load_text(p, prefer="test")
        if t is None:
            print("%-18s [读不到]" % ev)
            continue
        tt = han(t2s(t))
        best = (0.0, "", 0)
        for k, s in srcs.items():
            h, n = probe_hit(tt, s)
            r = h / max(1, n)
            if r > 0.01:
                print("%-18s %-22s %8.1f%% %8d" % (ev, k, r * 100, n))
            if r > best[0]:
                best = (r, k, n)
        if best[0] <= 0.01:
            print("%-18s %-22s %9s %8d" % (ev, "(零重叠)", "-", 0))
        verdicts[ev] = best

    print("\n" + "=" * 74)
    print("判定")
    print("=" * 74)
    for ev, (r, k, _n) in verdicts.items():
        if r > 0.5:
            tag = "❌ 严重同源：绝对值不可信，只能模型间相对比较"
        elif r > 0.05:
            tag = "⚠️ 部分重叠：绝对值需谨慎"
        else:
            tag = "✅ 零重叠：可作泛化结论"
        print("  %-18s %6.1f%%  %s" % (ev, r * 100, tag))


if __name__ == "__main__":
    main()
