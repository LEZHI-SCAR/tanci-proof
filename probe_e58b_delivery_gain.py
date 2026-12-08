# -*- coding: utf-8 -*-
"""E-58b：v5 交付版的收益裁定（**用底本行末真值表**作真值，独立于生产映射）。

════════════════════════════════════════════════════════════════════
E-58 失败原因：同列内 `bottom` 段与 `grid_model` 段不在同一韵句位 ⇒ 位序对不齐。

本版改用**生产端同一张真值表** `verse_punct_last`（含行末韵句的底本标点）：
  · 真值来源 = **1998 排印本**（独立底本），不是生产自己的映射
  · 生产端 `bottom`/`bottom_last` role 的标点就是从这张表直取的
  · `grid_model` role 的标点是**模型判的**（不查表）
⇒ ★ 同一张表既给真值、又被生产用于部分段的取值，
   **对 `grid_model` 段而言真值与被测方法不同源** ⇒ 不构成循环论证。

★ 更重要：这正是「反事实留出」的精神 ——
  `grid_model` 段在生产里是「查不到底本标点 ⇒ 走模型」的兜底，
  但用**韵句号**去查 `verse_punct_last` **能查到**（这正是 load_bottom_punct
  文档字符串里说的：grid 段对应的韵句全部是行末韵句，干净表查不到、
  含行末表查得到）⇒ **可以对同一段拿到它的底本真值**！
  ⇒ 于是 E-46「兜底段无真值」的结论**需要修订**：不是没有真值，
    而是生产**没去查那张表**。
"""
import collections
import os
import sys

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

import build_lhm_teng3 as PROD


def load_audit(path):
    d = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        f.readline()
        for ln in f:
            q = ln.rstrip("\n").split("\t")
            if len(q) < 9:
                continue
            d[(q[0], q[1], q[2], q[3])] = (q[6], q[7], q[8])
    return d


def main():
    new_path = os.path.join(BASE, "work", "teng3_v5_fill_model2_audit.tsv")
    base_path = os.path.join(BASE, "work", "teng3_full_fill_audit.tsv")
    if len(sys.argv) > 1:
        new_path = sys.argv[1]
    if len(sys.argv) > 2:
        base_path = sys.argv[2]

    print("=" * 78)
    print("E-58b v5 交付版收益裁定（真值 = 底本 1998 排印本「行末韵句标点表」）")
    print("=" * 78)

    bot = PROD.load_bottom_punct(use_last=True)
    if bot is None:
        print("★ 底本标点表缺失，无法裁定")
        return
    rowidx, row2v, seg_verses, vp, vp_last = bot
    print("  底本标点表载入完成：verse_punct %d 条，verse_punct_last %d 条"
          % (len(vp), len(vp_last)))

    new = load_audit(new_path)
    base = load_audit(base_path)
    common = set(new) & set(base)
    print("  列数 新 %d / 基 %d / 共同 %d" % (len(new), len(base), len(common)))

    stat = collections.Counter()
    trans = collections.Counter()
    n_gm = 0
    n_gm_truth = 0

    for k in common:
        n_pts, n_roles, _ = new[k]
        b_pts, b_roles, _ = base[k]
        np_ = n_pts.split("|")
        nr = n_roles.split("|")
        bp = b_pts.split("|")

        page, line = k[1], k[2]
        ri = rowidx.get((int(page), int(line)))
        if ri is None:
            continue
        sv = seg_verses.get(ri)
        if not sv:
            continue
        # 该列的段边界（grid 切点）
        L = len(new[k][2])
        segs = [(0, L)] if L <= PROD.VERSE_LEN else PROD.grid_spans(L)
        if len(sv) != len(segs):
            continue
        # 段边界相符才算可信（E-47 教训）
        if [(s, e) for (s, e, _v) in sv] != segs:
            continue
        vlist = [v for (_s, _e, v) in sv]

        for si, (role, new_p) in enumerate(zip(nr, np_)):
            if role != "grid_model":
                continue
            n_gm += 1
            v = vlist[si]
            truth = vp_last.get(v)
            if truth is None:
                continue
            n_gm_truth += 1
            old_p = bp[si] if si < len(bp) else "，"
            old_ok = (old_p == truth)
            new_ok = (new_p == truth)
            trans[(old_p, new_p, truth, old_ok, new_ok)] += 1
            if old_ok and not new_ok:
                stat["改错"] += 1
            elif new_ok and not old_ok:
                stat["改对"] += 1
            elif old_ok and new_ok:
                stat["都对"] += 1
            else:
                stat["都错"] += 1

    print()
    print("  grid_model 段总数（边界相符的可裁定部分）: %d" % n_gm)
    print("  其中能查到底本真值的: %d" % n_gm_truth)
    print()
    print("  ── 裁定结果 ──")
    tot = sum(stat.values())
    for k in ("改对", "改错", "都对", "都错"):
        print("     %-6s %6d  (%.2f%%)" % (k, stat[k], 100.0 * stat[k] / max(tot, 1)))
    print()
    if tot:
        acc_old = (stat["都对"] + stat["改对"]) / tot
        acc_new = (stat["都对"] + stat["改错"]) / tot
        print("  ★ 旧版(恒「，」)准确率 %.2f%%   新版(model2)准确率 %.2f%%   差 %+.2f 点"
              % (100 * acc_old, 100 * acc_new, 100 * (acc_new - acc_old)))
        print("  ★ 净收益 = 改对 − 改错 = %+d 段" % (stat["改对"] - stat["改错"]))
        print()
    print("  ── 转换明细（旧→新 / 底本真值 / 旧对否 / 新对否）──")
    for k, v in trans.most_common(20):
        print("     「%s」→「%s」 真值「%s」 旧%s 新%s   %5d"
              % (k[0], k[1], k[2], "对" if k[3] else "错", "对" if k[4] else "错", v))


if __name__ == "__main__":
    main()
