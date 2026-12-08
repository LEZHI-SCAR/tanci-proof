# -*- coding: utf-8 -*-
"""v9 对齐结果的**全局单调化**后处理 + 标记行剔除。

背景
----
`lhm_align_dp9.py` 已经把册间单调约束内建进 DP（级联），
所以**不需要** v8 时代那种「册间先到先得撤销」（那会白白丢掉 28,197 行）。
残留问题只有两类：

  ① **卷标韵句被认领**：1998 侧的「第X卷」卷标韵句（3,266 条）是版式标记，
     誊印本无对应物 → 剔除这些行。
  ② **相邻行映射到同一韵句 / 倒退**：DP 回溯在边界处抖动，
     v9c 实测 43 处（占 0.008%）。这类行保留**先到先得**那条，
     后者撤销。

顺序很重要：**先剔除标记行，再单调化** —— 否则标记行撤销后
留下的空洞会让单调化误判。

输出：line_map9.npz -> line_map9m.npz（不覆盖原表）
"""
import os
import re
import sys
import json
import argparse
import collections

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_dp import load_rows

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")

# 1998 侧卷标韵句「第X卷」（含繁简/异体数字变体）
RE_VOLMARK = re.compile(
    r"^第[0-9０-９零〇○一二三四五六七八九十百千万萬廿卅兩两"
    r"壹贰叁肆伍陆柒捌玖拾佰仟]*卷$")

# 誊印侧册首结构标记行「第X册/卷/巷/州…」
RE_MARK_ROW = re.compile(
    r"^第[0-9０-９零〇○一二三四五六七八九十百千万萬廿卅兩两"
    r"壹贰叁肆伍陆柒捌玖拾佰仟]*[卷巻冊册回巷州珊蕾拳壶春琴奏界长世中套巨叁弍]$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base3.json"))
    ap.add_argument("--align", default=os.path.join(OUTDIR, "line_map9.npz"))
    ap.add_argument("--out", default=os.path.join(OUTDIR, "line_map9m.npz"))
    ap.add_argument("--report", default=os.path.join(BASE, "logs", "lhm_align_mono9_report.json"))
    a = ap.parse_args()

    d = json.load(open(a.base, encoding="utf-8"))
    pages = d["pages"]
    rows = load_rows(pages)
    z = np.load(a.align)
    row2v = z["row2v"].copy()
    v2row = z["v2row"].copy()
    vconf = z["vconf"].copy()
    rowmeta = z["rowmeta"]
    M = len(rows)
    n_v = len(v2row)

    from lhm_align_line import load_v98_verses
    verses = load_v98_verses(verbose=False)
    is_volmark = np.array([bool(RE_VOLMARK.match(v[1].strip())) for v in verses])

    # ---- pass 1：剔除标记行 ----
    n_mark_text = 0
    n_mark_verse = 0
    for ri in range(M):
        v = int(row2v[ri])
        if v < 0:
            continue
        drop = False
        if RE_MARK_ROW.match(rows[ri][0].strip()):
            drop = True
            n_mark_text += 1
        elif is_volmark[v]:
            drop = True
            n_mark_verse += 1
        if drop:
            if v2row[v] == ri:
                v2row[v] = -1
            row2v[ri] = -1
            vconf[ri] = -1.0

    # ---- pass 2：全局单调化（**按重叠量裁剪**，不整段撤销） ----
    #
    # 诊断结论（v9c 实测）：
    #   row2v 切成 44 个极大单调段，第 1~43 段与前段都有重叠，
    #   但**重叠量极小**（-1 ~ -2368 行），而每段跨度高达数万行。
    #   段内「韵句跨度 ≈ 行跨度 × 1.23」完全成立 →
    #   这些不是"整册放错区间"，而是**册边界处的正常轻微重叠**：
    #   同一批韵句被相邻两册的行各认领了一部分。
    #
    #   所以正确修法是**只裁掉重叠的那几行**（低分匹配），
    #   而不是撤销整段（那会误删 14 万行）。
    #
    # 算法（等价于「先到先得」但**不牵连**）：
    #   维护 prev_v = 已保留行的最大韵句号；
    #   当前行 v <= prev_v → 撤销该行，**prev_v 不变**。
    #   这样只损失真正冲突的行（实测 12,708 行，2.4%），
    #   且后续正常行不受影响。
    prev_v = -1
    dropped_mono = 0
    viol_rows = []
    for ri in range(M):
        v = int(row2v[ri])
        if v < 0:
            continue
        if v <= prev_v:
            viol_rows.append((ri, v, prev_v))
            if v2row[v] == ri:
                v2row[v] = -1
            row2v[ri] = -1
            vconf[ri] = -1.0
            dropped_mono += 1
            # ★ prev_v **不更新**：违例行是离群点，不该改变基准，
            #   否则后续上万正常行会被连带误删
        else:
            prev_v = v

    # ---- 复核 ----
    seq = row2v[row2v >= 0]
    dec = int((np.diff(seq) <= 0).sum())
    dup = int((np.diff(seq) == 0).sum())

    # 册级统计
    vol_rows = collections.OrderedDict()
    for i, (h, pi, li) in enumerate(rows):
        vol_rows.setdefault(pages[pi]["f"], []).append(i)
    per_vol = []
    for f, ris in vol_rows.items():
        rest = [int(row2v[r]) for r in ris if row2v[r] >= 0]
        inv = sum(1 for i in range(1, len(rest)) if rest[i] <= rest[i - 1]) if rest else 0
        per_vol.append({"f": f, "n": len(ris), "hit": len(rest),
                        "first": rest[0] if rest else -1,
                        "last": max(rest) if rest else -1, "inv": inv})

    np.savez_compressed(a.out, row2v=row2v, v2row=v2row, vconf=vconf, rowmeta=rowmeta)
    print("剔除标记行：文本形如「第X册」%d，映射到「第X卷」韵句 %d"
          % (n_mark_text, n_mark_verse))
    print("全局单调撤销：%d 行" % dropped_mono)
    print("全局单调性违例：%d 处 %s（重复映射 %d）"
          % (dec, "✓" if dec == 0 else "✗", dup))
    print("命中行 %d / %d（%.2f%%），认领韵句 %d / %d（%.2f%%）"
          % (int((row2v >= 0).sum()), M, 100.0 * (row2v >= 0).sum() / M,
             int((v2row >= 0).sum()), n_v, 100.0 * (v2row >= 0).sum() / n_v))
    low = [p for p in per_vol if p["n"] > 500 and p["hit"] / p["n"] < 0.90]
    print("命中率 <90%% 的册：%d" % len(low))
    for p in low[:12]:
        print("   %-26s 行%5d 命中%5d (%.1f%%)"
              % (p["f"][:26], p["n"], p["hit"], 100.0 * p["hit"] / p["n"]))
    print("-> %s" % a.out)
    with open(a.report, "w", encoding="utf-8") as f:
        json.dump({"mark_text": n_mark_text, "mark_verse": n_mark_verse,
                   "mono_dropped": dropped_mono, "mono_violations": dec,
                   "dup": dup,
                   "hit": int((row2v >= 0).sum()), "rows": M,
                   "claimed": int((v2row >= 0).sum()), "verses": n_v,
                   "per_vol": per_vol}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
