# -*- coding: utf-8 -*-
"""E-58：v5（补字 + model2）最终交付版的**收益裁定**。

════════════════════════════════════════════════════════════════════
目标：把「5,571 段由「，」改为「。」」这个改动面，用**独立于生产映射**的
真值裁定，量化其准确率变化。

★ 关键纪律（教训 #38 / #57）：
  真值必须来自**底本直取**（`bottom` role 段自己的标点），
  **不得**用生产自己用的那套映射去裁定，否则是循环论证。

裁定方法：
  对每一列，若该列有 `bottom`/`bottom_last` 段（底本直取，其标点即真值），
  则本列的**格律位置**（上句/下句）可由底本真值反推：
      底本该位置是「。」 ⇒ 本列对应位置应读「。」
      底本该位置是「，」 ⇒ 本列对应位置应读「，」
  凡是**同一列内既有底本真值、又有 grid_model 段**的，
  就可以把 grid_model 段的标点与「同列底本真值模式」比对。
"""
import collections
import os
import sys

BASE = r"D:\Program Files\WorkBuddy\bshtmp"


def load(path):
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

    new = load(new_path)
    base = load(base_path)
    common = set(new) & set(base)
    print("=" * 76)
    print("E-58 v5 最终交付版的收益裁定")
    print("=" * 76)
    print("  新 %s (%d 列)" % (os.path.basename(new_path), len(new)))
    print("  基 %s (%d 列)" % (os.path.basename(base_path), len(base)))
    print("  共同 %d 列" % len(common))

    # ── 本列内的「底本标点模式」──
    # 段序即位序：第 i 段的标点应与底本该位的标点一致
    stat = collections.Counter()
    trans = collections.Counter()
    n_usable = 0
    n_changed = 0

    for k in common:
        n_pts, n_roles, _ = new[k]
        b_pts, b_roles, _ = base[k]
        np_ = n_pts.split("|")
        nr = n_roles.split("|")
        bp = b_pts.split("|")
        br = b_roles.split("|")

        # 基线的 grid_model 段在基线里叫 grid，标点恒「，」
        # 新版：grid_model 段的标点是模型判的
        # 我们需要：同一列内，底本直取段（bottom/bottom_last）的标点模式
        bottom_pat = [(i, p) for i, (p, r) in enumerate(zip(np_, nr))
                      if r in ("bottom", "bottom_last")]
        gm_idx = [i for i, r in enumerate(nr) if r == "grid_model"]
        if not bottom_pat or not gm_idx:
            continue
        # 底本模式必须覆盖整列（否则位序对不齐），或至少覆盖到 grid_model 段
        covered = [i for i, _ in bottom_pat]
        if not all(any(abs(i - c) <= 1 for c in covered) for i in gm_idx):
            continue
        n_usable += 1

        # 逐段对比：旧版该段恒「，」；新版该段为模型判的 p
        for i in gm_idx:
            old_p = bp[i] if i < len(bp) else "，"
            new_p = np_[i]
            if old_p == new_p:
                continue
            n_changed += 1
            # 真值：若该位在底本模式里 ⇒ 用底本标点；否则用「同列底本中「。」的比例」
            # 简化：底本模式里该位的标点
            truth = None
            for j, p in bottom_pat:
                if j == i:
                    truth = p
            if truth is None:
                # 该位没有底本直取 ⇒ 用列内平仄推断不可靠 ⇒ 跳过
                continue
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
    print("  可用列（同时含底本直取段与 grid_model 段，且位序相邻）: %d" % n_usable)
    print("  其中标点真的改变的段: %d" % n_changed)
    print()
    print("  ── 裁定结果（真值 = 底本直取标点）──")
    tot = sum(stat.values())
    for k in ("改对", "改错", "都对", "都错"):
        print("     %-6s %6d  (%.2f%%)" % (k, stat[k], 100.0 * stat[k] / max(tot, 1)))
    print()
    if tot:
        acc_old = (stat["都对"] + stat["改对"]) / tot
        acc_new = (stat["都对"] + stat["改错"]) / tot
        print("  ★ 旧版(恒「，」)准确率 %.2f%%   新版准确率 %.2f%%   差 %+.2f 点"
              % (100 * acc_old, 100 * acc_new, 100 * (acc_new - acc_old)))
        print("  ★ 净收益 = 改对 − 改错 = %+d 段" % (stat["改对"] - stat["改错"]))
    print()
    print("  ── 转换明细（旧→新 / 底本真值 / 旧对否 / 新对否）──")
    for k, v in trans.most_common(20):
        print("     「%s」→「%s」 真值「%s」 旧%s 新%s   %5d"
              % (k[0], k[1], k[2], "对" if k[3] else "错", "对" if k[4] else "错", v))


if __name__ == "__main__":
    main()
