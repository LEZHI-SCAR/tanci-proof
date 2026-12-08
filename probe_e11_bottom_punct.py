# -*- coding: utf-8 -*-
"""**替代联配对的新方案测算**：底本对齐直取标点 + 缺口回退模型。

════════════════════════════════════════════════════════════════════
背景
════════════════════════════════════════════════════════════════════
联配对已被否决（`probe_e9_teng_punct_acc.py`：none 82.30% > strict 72.48%
> lenient 56.34%），根因是**切错列（15.75%）让「相邻两列 = 一联」失效**。

但**底本对齐**（步骤 F 已产出 `line_map12mr.npz`，覆盖 94.08% 的誊印行）
能**直接给出该列对应韵句在 1998 排印本里的标点** —— 不依赖任何列间假设。

本脚本测算这个**混合方案**的端到端准确率：
  * 该列能对齐到、且底本韵句**文件内有真实标点**、且**不是行末韵句**
    ⇒ 直接用底本标点（准确率按定义 100%）；
  * 其余列 ⇒ 回退到 v3 的模型先验标点。

用法：
    D:/Python/Python314/python.exe probe_e11_bottom_punct.py \
        --audit work/teng3_none_audit.tsv
"""
import os
import re
import sys
import json
import time
import argparse
import collections

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
ALIGN_DIR = os.path.join(BASE, "work", "lhm_align_page")
ALIGN = os.path.join(ALIGN_DIR, "line_map12mr.npz")
SPLIT = os.path.join(ALIGN_DIR, "split_map.npz")
BASE3 = os.path.join(BASE, "work", "lhm_teng_base3.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True, help="v3 --audit 产出的 TSV")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    t0 = time.time()
    from lhm_v98_marked import load_v98_verses_marked
    from lhm_align_dp import load_rows

    verses = load_v98_verses_marked(verbose=True)
    d = json.load(open(BASE3, encoding="utf-8"))
    rows = load_rows(d["pages"])
    rowidx = {}
    for i, (h, pi, li) in enumerate(rows):
        rowidx[(pi, li)] = i
    z = np.load(ALIGN)
    row2v = z["row2v"]

    seg_of_row = collections.defaultdict(list)
    if os.path.exists(SPLIT):
        sz = np.load(SPLIT)
        for k in range(len(sz["spl_ri"])):
            seg_of_row[int(sz["spl_ri"][k])].append(
                (int(sz["spl_off"][k][0]), int(sz["spl_off"][k][1]),
                 int(sz["spl_v"][k])))

    rows_audit = []
    with open(a.audit, encoding="utf-8") as f:
        f.readline()
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 9:
                continue
            rows_audit.append({
                "page": int(p[1]), "line": int(p[2]), "nseg": int(p[5]),
                "puncts": p[6].split("|"), "roles": p[7].split("|"),
            })

    stat = collections.Counter()
    hit_bot = 0
    hit_model = 0
    n_bot = 0
    n_model = 0
    n_gold = 0

    for r in rows_audit:
        ri = rowidx.get((r["page"], r["line"]))
        if ri is None:
            continue
        v = int(row2v[ri])
        if v < 0:
            continue
        if r["nseg"] > 1 and ri in seg_of_row:
            vs = [vv for (_, _, vv) in sorted(seg_of_row[ri])]
        else:
            vs = [v]
        if len(vs) != r["nseg"]:
            continue

        for pt, vv in zip(r["puncts"], vs):
            vol, txt, pu, is_last, li, si = verses[vv]
            if not pu or is_last:
                continue          # 底本标点不可用（行末 = 排印产物）
            n_gold += 1
            n_bot += 1
            if pt == pu:
                hit_bot += 1
            else:
                stat["bottom_wrong"] += 1

    # 模型先验在「同样这批列」上的准确率（对照）
    gold_map = {}
    for vv in range(len(verses)):
        vol, txt, pu, is_last, li, si = verses[vv]
        if pu and not is_last:
            gold_map[vv] = pu
    for r in rows_audit:
        ri = rowidx.get((r["page"], r["line"]))
        if ri is None:
            continue
        v = int(row2v[ri])
        if v < 0:
            continue
        if r["nseg"] > 1 and ri in seg_of_row:
            vs = [vv for (_, _, vv) in sorted(seg_of_row[ri])]
        else:
            vs = [v]
        if len(vs) != r["nseg"]:
            continue
        for pt, vv in zip(r["puncts"], vs):
            pu = gold_map.get(vv, "")
            if not pu:
                continue
            n_model += 1
            if pt == pu:
                hit_model += 1

    n_col = len(rows_audit)
    cov = n_bot / max(1, n_col)
    acc_model = hit_model / max(1, n_model)
    acc_bot = hit_bot / max(1, n_bot)
    # 混合：可覆盖的列用底本（准确率 100%），其余回退模型
    hybrid = (n_bot * 1.0 + (n_col - n_bot) * acc_model) / max(1, n_col)

    print("\n════ 底本对齐取标点 · 混合方案测算 ════")
    print("  审计列 %d；其中**底本有干净标点**可直取 %d（覆盖率 %.1f%%）"
          % (n_col, n_bot, 100.0 * cov))
    print("  · 直取部分：v3 标点与底本一致 %d / %d = %.2f%%（模型先验在这些列上是这个数）"
          % (hit_model, n_model, 100.0 * acc_model))
    print("  · 若直接用底本标点覆盖这 %d 列 ⇒ 该部分准确率 **100%%**" % n_bot)
    print("  · 剩余 %d 列回退模型（按 %.2f%% 计）" % (n_col - n_bot, 100.0 * acc_model))
    print("  ★ 混合方案端到端准确率上限 ≈ **%.2f%%**（纯模型基线 %.2f%%，+%.2f 个点）"
          % (100.0 * hybrid, 100.0 * acc_model, 100.0 * (hybrid - acc_model)))
    print("  ⇒ 前提：v3 需接入步骤 F 的对齐表（覆盖 94.08% 的誊印行），")
    print("     且底本标点只用「文件内真实 + 非行末」的那部分。")

    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump({"n_col": n_col, "n_bottom": n_bot, "coverage": cov,
                       "model_acc_on_same": hit_model / max(1, n_model),
                       "hybrid_upper": hybrid}, f, ensure_ascii=False, indent=1)
        print("\n-> %s" % a.out)
    print("耗时 %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
