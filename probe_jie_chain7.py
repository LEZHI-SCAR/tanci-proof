# -*- coding: utf-8 -*-
"""**离线对照**：《再造天》刻本断句策略（用已落盘的概率，零模型成本）。

策略
----
  A. pure_free      纯自由断句（单阈值）
  B. grid_hard      格律硬约束（相位由整组落点统计）
  C. chain7         **7 字链**混合：链上落点弱阈值保留，链外落点强阈值保留
  D. chain7+grid    链 + 相位格律双证据

背景（实测）
------------
  * 《再造天》**不是严格七言**：模型落点落在「7 的倍数位」的比率仅 **2.9%**
    （随机期望 14.3%）⇒ 格律硬约束（E-60 在排印本上的定案）**不适用**。
  * 但模型在**全局连续流**上的落点间隔 **7 字占 27%**（最高单值）
    ⇒ 模型确实学到了 7 字句先验，只是**栏内相位随机**（栏不总从联首开始）。
  * ⇒ 用「**间隔恰为 7 的落点对**」作**自证证据**（不需要假设相位），
    可同时保住韵文联末与散文句界。

用法：probe_jie_chain7.py --npz work/jie_probe_zaizt.npz
"""
import argparse
import collections
import json
import os
import re

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
LAB = ["NONE", "，", "。", "？", "！"]
STEP = 7


def load(npz):
    z = np.load(npz, allow_pickle=True)
    return (z["tp"], z["bp"], z["valid"], str(z["chars"]), z["spans"])


def chain_mark(BP, VA, th_low, th_mid):
    """在**全局连续流**上找「间隔恰为 7 的落点对」，标记链上位置。"""
    n = len(BP)
    on = np.zeros(n, dtype=bool)
    strong = BP[:, 1] >= th_mid
    weak = (BP[:, 1] >= th_low) & VA
    for i in range(n - STEP):
        if weak[i] and strong[i + STEP]:
            on[i] = True
            on[i + STEP] = True
    return on, weak


def render(chars, TP, s0, s1, keep):
    out = []
    for i in range(s1 - s0):
        gi = s0 + i
        if keep[gi]:
            p = float(TP[gi, 1:].max())
            out.append((chars[gi], LAB[int(TP[gi, 1:].argmax()) + 1], round(p, 2)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--samples", default=None)
    a = ap.parse_args()

    TP, BP, VA, chars, SP = load(a.npz)
    n = len(BP)
    print("字符 %d｜栏 %d" % (n, len(SP)))

    print("\n═══ ① 各策略的落点规模 ═══")
    strategies = {}
    # A. 纯自由断句
    for th in (0.5, 0.6, 0.7, 0.8):
        keep = VA & (BP[:, 1] >= th)
        strategies["A_free%.1f" % th] = keep
    # C. 7 字链混合
    for lo, mid, hi in ((0.3, 0.5, 0.8), (0.3, 0.4, 0.7), (0.2, 0.4, 0.6)):
        on, weak = chain_mark(BP, VA, lo, mid)
        keep = weak & (on | (BP[:, 1] >= hi))
        strategies["C_chain(%.1f/%.1f/%.1f)" % (lo, mid, hi)] = keep
    # B. 格律硬约束（全局相位）
    for th in (0.5, 0.6):
        weak = VA & (BP[:, 1] >= th)
        best_r, best_hit = 0, -1
        for r0 in range(STEP):
            hit = 0
            for i in range(n):
                if weak[i] and (i - r0) % STEP == 6:
                    hit += 1
            if hit > best_hit:
                best_r, best_hit = r0, hit
        keep = np.zeros(n, dtype=bool)
        for i in range(n):
            if weak[i] and (i - best_r) % STEP == 6:
                keep[i] = True
        strategies["B_grid%.1f(r=%d)" % (th, best_r)] = keep

    for k, keep in strategies.items():
        cnt = []
        for (s0, s1, pi, ci) in SP:
            cnt.append(int(keep[s0:s1].sum()))
        cnt = np.array(cnt)
        print("   %-26s 落点 %5d｜每栏 %.2f｜0点栏 %.1f%%"
              % (k, int(keep.sum()), cnt.mean(), 100.0 * float((cnt == 0).mean())))

    print("\n═══ ② 「间隔=7 的落点对」证据量 ═══")
    for mid in (0.4, 0.5, 0.6):
        on, weak = chain_mark(BP, VA, 0.3, mid)
        n_on = int(on.sum())
        # 链上落点中，相邻间隔为 7 的对数
        idx = np.where(on)[0]
        d = collections.Counter(np.diff(idx).tolist())
        print("   th_mid=%.1f：链上位置 %d（%.1f%%）｜相邻间隔 Top6: %s"
              % (mid, n_on, 100.0 * n_on / max(1, n), d.most_common(6)))

    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            for name, keep in strategies.items():
                f.write("@@%s\n" % name)
                for (s0, s1, pi, ci) in SP:
                    pts = render(chars, TP, s0, s1, keep)
                    if not pts:
                        continue
                    f.write("p%d c%d | %s\n" % (pi, ci, chars[s0:s1]))
                    f.write("     → %s\n" % " ".join("%s%s(%.2f)" % (c, p, cf) for c, p, cf in pts))
        print("\n对照样本：%s" % a.out)

    if a.samples:
        keep = strategies.get("C_chain(0.3/0.5/0.8)")
        with open(a.samples, "w", encoding="utf-8", newline="\n") as f:
            for (s0, s1, pi, ci) in SP:
                if not (35 <= pi <= 70):
                    continue
                pts = render(chars, TP, s0, s1, keep)
                if not pts:
                    continue
                f.write("p%d c%d | %s\n" % (pi, ci, chars[s0:s1]))
                f.write("     → %s\n" % " ".join("%s%s(%.2f)" % (c, p, cf) for c, p, cf in pts))
        print("链式样本：%s" % a.samples)


if __name__ == "__main__":
    main()
