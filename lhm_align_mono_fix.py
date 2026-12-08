# -*- coding: utf-8 -*-
"""册间单调性修复 + 标记行剔除。

两个问题
--------
**① 册标记/卷标记行是噪声。**
誊印每册开头有「第X册」「第X卷」这类**结构性标记**，1998 侧没有「第X册」，
所以它们必然是误配。实测册52/53 边界：行164354「第五三册」被匹配到
V194923「册立昭仪第一宫」(0.40)，把整册起点**拉早了 700 韵句**，
连带让后面几百行与前一册抢同一批韵句。
→ 剔除：① 文本形如「第X册」的行；② 映射到 1998 侧「第X卷」韵句的行
  （1998 的卷标记由补行机制单独处理，不参与对齐）。

**② DP 按册独立求解，册与册之间没有约束。**
每册 DP 会在边界处多吃一点，导致第 i+1 册的首个已对齐韵句 ≤ 第 i 册的末个
已对齐韵句（171 处重叠）。按**先到先得**裁决：后册里映射到 ≤ 前册末韵句的
行一律撤销（这些行本来就是弱匹配）。

输出：line_map8.npz -> line_map8m.npz（另存，不覆盖）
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

# 册/卷标记（含繁简数字变体）
RE_MARK = re.compile(r"^第[0-9０零〇○一二三四五六七八九十百千万兩两廿卅壹贰叁肆伍陆柒捌玖拾佰仟]"
                      r"[卷巻冊册回]$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base3.json"))
    ap.add_argument("--align", default=os.path.join(OUTDIR, "line_map8.npz"))
    ap.add_argument("--out", default=os.path.join(OUTDIR, "line_map8m.npz"))
    ap.add_argument("--report", default=os.path.join(BASE, "logs", "lhm_align_mono_report.json"))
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

    # 1998 侧卷标记韵句 -> True（这些不参与对齐，由补行机制单独处理）
    from lhm_align_line import load_v98_verses
    verses = load_v98_verses(verbose=False)
    is_volmark = np.array([bool(RE_MARK.match(v[1].strip())) for v in verses])

    # ---- pass 1：剔除标记行 ----
    n_mark_text = 0
    n_mark_verse = 0
    for ri in range(M):
        v = int(row2v[ri])
        if v < 0:
            continue
        drop = False
        if RE_MARK.match(rows[ri][0].strip()):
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

    # ---- pass 2：册间单调（先到先得） ----
    vol_rows = collections.OrderedDict()
    for i, (h, pi, li) in enumerate(rows):
        vol_rows.setdefault(pages[pi]["f"], []).append(i)
    prev_end = -1
    dropped_mono = 0
    per_vol = []
    for f, ris in vol_rows.items():
        for r in ris:
            v = int(row2v[r])
            if v >= 0 and v <= prev_end:
                if v2row[v] == r:
                    v2row[v] = -1
                row2v[r] = -1
                vconf[r] = -1.0
                dropped_mono += 1
        rest = [int(row2v[r]) for r in ris if row2v[r] >= 0]
        if rest:
            seq = rest
            inv = sum(1 for i in range(1, len(seq)) if seq[i] <= seq[i - 1])
            prev_end = max(prev_end, max(seq))
            per_vol.append({"f": f, "n": len(ris), "hit": len(rest),
                            "first": seq[0], "last": max(seq), "inv": inv})

    seq = row2v[row2v >= 0]
    dec = int((np.diff(seq) <= 0).sum())
    np.savez_compressed(a.out, row2v=row2v, v2row=v2row, vconf=vconf, rowmeta=rowmeta)
    print("剔除标记行：文本形如「第X册」%d，映射到「第X卷」韵句 %d"
          % (n_mark_text, n_mark_verse))
    print("册间单调撤销：%d 行" % dropped_mono)
    print("全局单调性违例：%d 处 %s" % (dec, "✓" if dec == 0 else "✗"))
    print("命中行 %d / %d（%.2f%%），认领韵句 %d（%.2f%%）"
          % (int((row2v >= 0).sum()), M, 100.0 * (row2v >= 0).sum() / M,
             int((v2row >= 0).sum()), 100.0 * (v2row >= 0).sum() / n_v))
    print("-> %s" % a.out)
    with open(a.report, "w", encoding="utf-8") as f:
        json.dump({"mark_text": n_mark_text, "mark_verse": n_mark_verse,
                   "mono_dropped": dropped_mono, "mono_violations": dec,
                   "hit": int((row2v >= 0).sum()), "rows": M,
                   "claimed": int((v2row >= 0).sum()), "verses": n_v,
                   "per_vol": per_vol}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
