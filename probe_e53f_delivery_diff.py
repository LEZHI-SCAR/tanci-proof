# -*- coding: utf-8 -*-
"""E-53f 已交付版（11-03 补字版）与新版（11-09 model2 非补字版）的差异构成。

════════════════════════════════════════════════════════════════════
两版差异可能来自三个**互相独立**的来源，必须分开，否则会误判：
  ① **补字**：11-03 版开了 `--fill-missing on`（Tier 1 补字 21,316 字），新版没开
  ② **模型权重迭代**：`role=model` 段的标点由模型给 ⇒ checkpoint 不同就会有差异
  ③ **本次改动**：`role=grid` → `grid_model`（内部切点由「恒，」改为「模型定」）
  ★ 另有一层**滑窗上下文效应**：标点模型按整册文字流滑窗推理 ⇒
    ① 的补字会改变后续窗口的上下文 ⇒ ②③ 的差异会被放大/改变。

⇒ 本脚本给出逐列逐段的差异分解，供交付决策用。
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
            d[(q[0], q[1], q[2], q[3])] = (int(q[5]), q[6], q[7], q[8])
    return d


def main():
    old_path = os.path.join(BASE, "work", "teng3_full_fill_audit.tsv")
    new_path = os.path.join(BASE, "work", "teng3_v4_model2_audit.tsv")
    if len(sys.argv) > 1:      # 可覆盖新版本路径（补字版对照用）
        new_path = sys.argv[1]
    if len(sys.argv) > 2:      # 可覆盖旧版本路径
        old_path = sys.argv[2]
    print("旧（11-03 补字版 · grid 恒「，」）: %s" % os.path.basename(old_path))
    print("新（11-09 非补字 · grid_model）  : %s" % os.path.basename(new_path))
    print("载入 …", flush=True)
    old = load(old_path)
    new = load(new_path)
    print("  列数 旧 %d / 新 %d" % (len(old), len(new)))

    common = set(old) & set(new)
    print("  共同列 %d" % len(common))

    n_txt_diff = 0
    n_nseg_diff = 0
    seg_diff = collections.Counter()
    role_map = collections.Counter()
    trans = collections.Counter()
    txt_examples = []
    n_grid_changed = 0
    n_model_changed = 0
    n_bottom_changed = 0

    for k in common:
        o_nseg, o_pts, o_roles, o_txt = old[k]
        n_nseg, n_pts, n_roles, n_txt = new[k]
        if o_txt != n_txt:
            n_txt_diff += 1
            if len(txt_examples) < 6:
                txt_examples.append((k, o_txt, n_txt))
        if o_nseg != n_nseg:
            n_nseg_diff += 1
            continue
        op = o_pts.split("|")
        orl = o_roles.split("|")
        np_ = n_pts.split("|")
        nrl = n_roles.split("|")
        if len(op) != len(np_) or len(orl) != len(nrl):
            continue
        for r_old, r_new, p_old, p_new in zip(orl, nrl, op, np_):
            if r_old != r_new:
                role_map[(r_old, r_new)] += 1
            if p_old != p_new:
                seg_diff[r_old] += 1
                trans[(r_old, r_new, p_old, p_new)] += 1
                if r_old == "grid":
                    n_grid_changed += 1
                elif r_old == "model":
                    n_model_changed += 1
                else:
                    n_bottom_changed += 1

    print()
    print("=" * 74)
    print("差异分解（旧 → 新）")
    print("=" * 74)
    print("  ① 文字（汉字流）不同的列：%d  ⇒ 这是**补字**造成（新版未开补字）" % n_txt_diff)
    for k, a, b in txt_examples:
        print("       %s" % (k,))
        print("          旧=%s" % a[:30])
        print("          新=%s" % b[:30])
    print("  段数不同的列：%d" % n_nseg_diff)
    print()
    print("  role 变化：")
    for k, v in role_map.most_common():
        print("     %-12s → %-12s %7d" % (k[0], k[1], v))
    print()
    print("  标点发生变化的段，按**旧 role**归类：")
    for k, v in seg_diff.most_common():
        print("     %-12s %7d" % (k, v))
    print("     其中 grid（本次改动面）%d   model（模型权重/上下文）%d   其它 %d"
          % (n_grid_changed, n_model_changed, n_bottom_changed))
    print()
    print("  转换明细（旧role → 新role，旧标点 → 新标点）：")
    for k, v in trans.most_common(12):
        print("     %-12s → %-12s  「%s」→「%s」 %7d" % (k[0], k[1], k[2], k[3], v))

    print()
    print("  ★ 交付判读：")
    if n_txt_diff:
        print("     · 两版**不是同一口径**（旧补字、新未补字）⇒ 逐行直接对比会混淆，")
        print("       真正的干净对照是「补字+fixed」对「补字+model2」（即 E-53f 的补字版双跑）。")
    if n_model_changed:
        print("     · `model` 段有 %d 段标点变化 ⇒ **checkpoint 或滑窗上下文不同**；"
              % n_model_changed)
        print("       ⇒ 这一部分**不是**本次改动带来的。")


if __name__ == "__main__":
    main()
