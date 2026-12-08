# -*- coding: utf-8 -*-
"""E-57 「补字 ⇒ 模型滑窗上下文连锁」的规模精确测量。

════════════════════════════════════════════════════════════════════
背景：E-53f 发现「已交付补字版」与「新版非补字版」在 `role=model` 段
有 1,904 段标点差异。当时归因为「补字改变了文字流 ⇒ 改变了标点模型的
滑窗上下文 ⇒ 预测随之改变」。

★ 但那个归因是**推断**，不是测量。本脚本做真正的测量：
  把两版审计表逐列逐段对齐，统计 `role=model` 段的标点差异，
  并按**差异列在全书中的位置**分析其分布特征：
    - 若差异确实源于滑窗上下文，则差异应**沿列序扩散**（前后邻居也变）
    - 若差异是模型权重迭代所致，则差异应**随机散布**
  ⇒ 用「差异列的最近邻是否也差异」的**邻域污染率**作探针。

同时测量一个更关键的量：
  **补字本身改变了多少列的文字** ⇒ 即滑窗输入改变的规模上界。
"""
import collections
import os
import sys

BASE = r"D:\Program Files\WorkBuddy\bshtmp"


def load(path):
    d = {}
    order = []
    with open(path, encoding="utf-8", errors="replace") as f:
        f.readline()
        for ln in f:
            q = ln.rstrip("\n").split("\t")
            if len(q) < 9:
                continue
            k = (q[0], q[1], q[2], q[3])
            d[k] = (int(q[5]), q[6], q[7], q[8])
            order.append(k)
    return d, order


def main():
    old_path = os.path.join(BASE, "work", "teng3_full_fill_audit.tsv")   # 补字版
    new_path = os.path.join(BASE, "work", "teng3_v4_model2_audit.tsv")   # 非补字版
    if len(sys.argv) > 1:
        new_path = sys.argv[1]
    if len(sys.argv) > 2:
        old_path = sys.argv[2]

    print("=" * 78)
    print("E-57 「补字 ⇒ 模型滑窗上下文连锁」的规模测量")
    print("=" * 78)
    print("  旧（补字版）: %s" % os.path.basename(old_path))
    print("  新（非补字）: %s" % os.path.basename(new_path))
    print("载入 …", flush=True)
    old, order = load(old_path)
    new, _ = load(new_path)
    print("  列数 旧 %d / 新 %d  共同 %d" % (len(old), len(new), len(set(old) & set(new))))

    # ── ① 文字差异规模（滑窗输入改变的上界）──
    txt_diff = set()
    for k in set(old) & set(new):
        if old[k][3] != new[k][3]:
            txt_diff.add(k)
    print()
    print("① 文字差异（补字造成的输入改变）")
    print("   %d 列 / %d 列 = %.3f%%" % (len(txt_diff), len(old), 100.0 * len(txt_diff) / len(old)))

    # ── ② model 段标点差异 ──
    model_diff_cols = set()
    model_diff_segs = 0
    by_role = collections.Counter()
    for k in set(old) & set(new):
        o_pts, o_roles = old[k][1], old[k][2]
        n_pts, n_roles = new[k][1], new[k][2]
        op = o_pts.split("|")
        orr = o_roles.split("|")
        np_ = n_pts.split("|")
        changed = False
        for a, b, r in zip(op, np_, orr):
            if a != b:
                by_role[r] += 1
                if r == "model":
                    model_diff_segs += 1
                    changed = True
        if changed:
            model_diff_cols.add(k)
    print()
    print("② 标点差异按【旧版 role】分解")
    for r, n in by_role.most_common():
        print("   role=%-12s %6d 段" % (r, n))
    print("   ⇒ model 段差异 %d 段，分布在 %d 列" % (model_diff_segs, len(model_diff_cols)))

    # ── ③ ★ 邻域污染率探针 ──
    # 若差异源于滑窗上下文（局部窗口效应），则差异列的近邻更可能也差异。
    # 若差异源于模型权重迭代（全局参数差），则差异应随机散布。
    pos = {k: i for i, k in enumerate(order)}
    sorted_model_cols = sorted(model_diff_cols, key=lambda k: pos.get(k, 0))
    idxs = [pos[k] for k in sorted_model_cols if k in pos]
    print()
    print("③ ★ 邻域污染率探针（区分「滑窗局部效应」与「权重全局迭代」）")
    allidx = set(idxs)
    for W in (1, 2, 5, 10, 20):
        near = 0
        tot = 0
        for i in idxs:
            for d in range(-W, W + 1):
                if d == 0:
                    continue
                j = i + d
                if 0 <= j < len(order):
                    tot += 1
                    if j in allidx:
                        near += 1
        print("   距离 ±%-2d 列的邻域中，同为差异列的比例 = %6.2f%%  (%d/%d)"
              % (W, 100.0 * near / max(tot, 1), near, tot))
    base = len(model_diff_cols) / max(len(old), 1)
    print("   ⇒ 随机散布基线（差异列占全书比）= %.4f%%" % (100 * base))
    print("   ★ 判定：邻域比例「显著高于基线」⇒ 滑窗局部效应；"
          "「接近基线」⇒ 全局权重迭代")

    # ── ④ model 段差异列与文字差异列的重合度 ──
    both = model_diff_cols & txt_diff
    print()
    print("④ model 段标点差异列 与 文字差异列 的重合")
    print("   model 差异列 %d   文字差异列 %d   重合 %d (%.1f%% of model 差异列)"
          % (len(model_diff_cols), len(txt_diff), len(both),
             100.0 * len(both) / max(len(model_diff_cols), 1)))
    print("   ⇒ 若重合率低 ⇒ model 差异**不是**由本列文字改变直接引起，"
          "而是滑窗上下文从**邻近列**传导而来")


if __name__ == "__main__":
    main()
