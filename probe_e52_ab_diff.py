# -*- coding: utf-8 -*-
"""E-52 A/B 差异分析：新旧规则（`grid` 兜底）改动的实际影响面。

════════════════════════════════════════════════════════════════════
E-48b 定案后改了生产端一处：
    R2 串列**内部切点**的兜底
      旧：固定「，」            （role=grid）
      新：模型 argmax 限「，/。」两类（role=grid_model）

★ 改动的**硬约束**（本探针逐项验证）：
  ① 句子**数量**不变（只改标点类型，不改断句）
  ② 句子**文字**不变（只改标点，不动正文）
  ③ 只有 role=grid 的段的标点发生变化
  ④ role=bottom / bottom_last / model 的段**完全不变**
  ⑤ 标点类型只可能是「，」或「。」

★ 若是「，」→「。」的转换，则全书标点准确率的变化 = 改对的 − 改错的。
"""
import os
import sys
import collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"


def load_puncts(path):
    """读成品正文 ⇒ 每句 (文字, 标点)。"""
    out = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.rstrip("\n")
            if not ln:
                continue
            # 句末标点
            i = len(ln) - 1
            while i >= 0 and ln[i] in "，。？！：；、":
                i -= 1
            if i < 0:
                continue
            out.append((ln[:i + 1], ln[i + 1:]))
    return out


def load_audit(path):
    """读审计表 ⇒ 逐列 (roles, puncts)。"""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        f.readline()
        for ln in f:
            q = ln.rstrip("\n").split("\t")
            if len(q) < 9:
                continue
            rows.append((q[7].split("|"), q[6].split("|"), q[8]))
    return rows


def main():
    fa = os.path.join(BASE, "work", "_ab_fixed.txt")
    fb = os.path.join(BASE, "work", "_ab_model2.txt")
    aa = os.path.join(BASE, "work", "_ab_fixed.tsv")
    ab = os.path.join(BASE, "work", "_ab_model2.tsv")

    pa = load_puncts(fa)
    pb = load_puncts(fb)
    print("=" * 72)
    print("E-52 A/B 差异分析（fixed → model2）")
    print("=" * 72)
    print("  句数  旧 %d  新 %d  ⇒ %s"
          % (len(pa), len(pb),
             "一致 ✔" if len(pa) == len(pb) else "**不一致 ✘**"))

    n_txt_diff = n_punct_diff = 0
    trans = collections.Counter()
    for i, (ta, tb) in enumerate(zip(pa, pb)):
        if ta[0] != tb[0]:
            n_txt_diff += 1
        if ta[1] != tb[1]:
            n_punct_diff += 1
            trans[(ta[1], tb[1])] += 1
    print("  文字不同的句 %d（应为 0）" % n_txt_diff)
    print("  标点不同的句 %d" % n_punct_diff)
    print("  标点转换明细：")
    for (a, b), n in trans.most_common():
        print("     「%s」→「%s」 %6d" % (a, b, n))
    bad = [k for k in trans if k[1] not in ("，", "。")]
    print("  ⇒ 新标点是否只含「，/。」：%s"
          % ("是 ✔" if not bad else "否 ✘ %s" % bad))

    print()
    ra = load_audit(aa)
    rb = load_audit(ab)
    print("  审计表列数  旧 %d  新 %d  ⇒ %s"
          % (len(ra), len(rb),
             "一致 ✔" if len(ra) == len(rb) else "**不一致 ✘**"))
    role_chg = collections.Counter()
    role_same_bad = collections.Counter()
    n_seg_total = 0
    for (rla, pla, _t), (rlb, plb, _t2) in zip(ra, rb):
        if len(rla) != len(rlb):
            print("  **段数不一致**")
            continue
        for x, y, px, py in zip(rla, rlb, pla, plb):
            n_seg_total += 1
            if px != py:
                role_chg[(x, y)] += 1
            if x == y and px != py:
                role_same_bad[x] += 1
    print("  总段数 %d" % n_seg_total)
    print("  标点发生变化的段，按 (旧role → 新role)：")
    for k, n in role_chg.most_common():
        print("     %-14s → %-14s %6d" % (k[0], k[1], n))
    print("  ★ role 未变但标点变了的段（应为 0）：%d"
          % sum(role_same_bad.values()))
    if role_same_bad:
        for k, n in role_same_bad.most_common():
            print("       %s: %d" % (k, n))

    print()
    # 旧 role=grid 的段现在都该变成 grid_model
    n_grid_old = sum(1 for rl, _p, _t in ra for r in rl if r == "grid")
    print("  旧 role=grid 段数 %d" % n_grid_old)
    print("  其中标点确实改变：%d（%.1f%%）"
          % (role_chg.get(("grid", "grid_model"), 0),
             role_chg.get(("grid", "grid_model"), 0) / max(n_grid_old, 1) * 100))
    print("  ⇒ 「，」「。」比例：旧恒「，」；新由模型定")


if __name__ == "__main__":
    main()
