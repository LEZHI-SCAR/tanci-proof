# -*- coding: utf-8 -*-
"""**探针：定位「步骤 F 对齐链里 ri 丢失」的具体环节（E-4i）**

════════════════════════════════════════════════════════════════════
问题
════════════════════════════════════════════════════════════════════
《榴花梦》誊印本 v3 机械校对版全书 563,186 列中，约 **4% 的列**在
`build_lhm_teng3.py` 里拿不到可用的韵句号 ⇒ 这些列只能走
`model` / `grid` 兜底路径（全书 73,734 段 = 12.14%）。

⇒ 落点修正后，下一步优先工作线 = **扩展步骤 F 的对齐覆盖**。
⇒ 但必须先查清：**到底是哪一环丢的**。

════════════════════════════════════════════════════════════════════
★ 关键区分：两种完全不同的丢失机制
════════════════════════════════════════════════════════════════════
`build_lhm_teng3.py` 取韵句号的路径：

    ri = bot[0].get((pi, li))          # bot[0] = rowidx（(页,行) -> ri）
    if ri is not None:
        if len(segs) == 1:              # R1 整列一句
            v = int(bot[1][ri])         # bot[1] = row2v
            if v >= 0: vlist = [v]      # ★ v < 0 ⇒ 仍然拿不到！
        else:                           # R2 串列
            sv = bot[2].get(ri)         # bot[2] = seg_verses（split_map）
            ...

⇒ **丢失机制 A**：`rowidx` 里**根本没有** (pi, li) 这个键
   ⇒ 该行压根不在对齐表的 rowmeta 里。
⇒ **丢失机制 B**：`rowidx` **有**这个键，但 `row2v[ri] == -1`
   ⇒ 该行在表里，但**没对齐到任何 1998 韵句**（对齐失败）。

⚠️ 这两者在「拿不到韵句号」的现象上**完全一样**，
   但**根因和解法完全不同**：A 是「表没覆盖到」，B 是「对齐没成功」。

本脚本逐环节统计：
  ① 册级锚点（vol_anchor8.json）覆盖多少册
  ② 行级 DP（line_map12.npz）的有效对齐行
  ③ 全局单调化（line_map12m.npz）
  ④ 局部重定位（line_map12mr.npz）
  ⑤ rowmeta 覆盖 vs base3 总行数（区分 A / B）
并把 A / B 在**列级**上量化（串列 / 整列一句分别算）。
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
BASE3 = os.path.join(BASE, "work", "lhm_teng_base3.json")
SPLIT = os.path.join(ALIGN_DIR, "split_map.npz")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", default=None,
                    help="全书审计表 TSV（用于列级量化）")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()

    from lhm_align_dp import load_rows

    # ---------- 底稿 ----------
    d = json.load(open(BASE3, encoding="utf-8"))
    rows = load_rows(d["pages"])
    print("  底稿 base3：%d 页 / %d 行" % (len(d["pages"]), len(rows)))

    # base3 自身的 (pi,li) -> 行下标
    base_rowidx = {}
    for i, (h, pi, li) in enumerate(rows):
        base_rowidx[(pi, li)] = i

    # ---------- 各环节产物 ----------
    stages = [("②行级DP", "line_map12.npz"),
              ("③全局单调化", "line_map12m.npz"),
              ("④局部重定位", "line_map12mr.npz")]
    data = {}
    for label, fn in stages:
        p = os.path.join(ALIGN_DIR, fn)
        if not os.path.exists(p):
            print("  [缺] %s" % fn)
            continue
        z = np.load(p, allow_pickle=True)
        r2v = z["row2v"]
        rm = z["rowmeta"]
        n_align = int((r2v >= 0).sum())
        data[label] = {"file": fn, "row2v": r2v, "rowmeta": rm,
                       "n_rows": len(r2v), "n_align": n_align,
                       "n_v": len(z["v2row"])}
        print("  %s %-22s 行 %d  对齐成功 %d（%.2f%%）  v2row %d"
              % (label, fn, len(r2v), n_align,
                 100.0 * n_align / max(1, len(r2v)), len(z["v2row"])))

    # ---------- ① 册级锚点 ----------
    va_path = os.path.join(ALIGN_DIR, "vol_anchor8.json")
    if os.path.exists(va_path):
        va = json.load(open(va_path, encoding="utf-8"))
        print("  ①册级锚点 vol_anchor8.json：%d 条" % len(va)
              + ("  键样例 %s" % list(va)[:3] if va else ""))

    # ---------- ⑤ A / B 机制区分（以最终产物为准）----------
    final = data.get("④局部重定位")
    if final is None:
        print("  [错] 缺最终对齐表")
        return
    r2v = final["row2v"]
    rm = final["rowmeta"]

    # rowmeta 覆盖的 (pi,li)
    aligned_rowidx = {}
    for ri in range(len(rm)):
        aligned_rowidx[(int(rm[ri][0]), int(rm[ri][1]))] = ri

    n_base = len(base_rowidx)
    n_meta = len(aligned_rowidx)
    # rowmeta 里有多少 (pi,li) 在 base3 中不存在（版本错配的信号）
    n_meta_orphan = sum(1 for k in aligned_rowidx if k not in base_rowidx)
    # base3 里有但 rowmeta 没覆盖的行
    n_base_uncovered = sum(1 for k in base_rowidx if k not in aligned_rowidx)

    print()
    print("──── 机制 A / B 区分（以最终对齐表为准）────")
    print("  base3 总行数            %d" % n_base)
    print("  rowmeta 覆盖的 (pi,li)  %d" % n_meta)
    print("  ★ rowmeta 里有、base3 里没有（版本错配信号）：%d" % n_meta_orphan)
    print("  ★ base3 里有、rowmeta 没覆盖              ：%d" % n_base_uncovered)
    print("  row2v >= 0（对齐成功）  %d（%.2f%%）"
          % (final["n_align"], 100.0 * final["n_align"] / max(1, n_meta)))

    # 行级 A / B
    n_A = 0   # 有 ri 但 v<0
    n_B = 0   # 无 ri
    for (pi, li), ri in base_rowidx.items():
        if ri in aligned_rowidx.values() if False else False:
            pass
    # 用 rowmeta 直接建 base_rowidx -> ri 的映射（rowmeta 与 base3 同序时）
    same_order = all(int(rm[i][0]) == rows[i][1] and int(rm[i][1]) == rows[i][2]
                     for i in range(min(len(rm), len(rows))))
    print("  rowmeta 与 base3 行序**逐行同序**：%s" % ("是" if same_order else "否"))

    if same_order:
        n_A = int((r2v < 0).sum())
        n_B = n_base - len(rm) if len(rm) < n_base else 0
        print("  ⇒ 机制 A（行在表里但 v<0，即对齐失败）：%d 行（%.2f%%）"
              % (n_A, 100.0 * n_A / n_base))
        print("  ⇒ 机制 B（行不在表里，即表没覆盖到）  ：%d 行（%.2f%%）"
              % (n_B, 100.0 * n_B / n_base))

    # ---------- 列级量化 ----------
    col_stat = collections.Counter()
    if a.audit and os.path.exists(a.audit):
        print()
        print("──── 列级量化（全书审计表）────")
        n_col = n_col_no_ri = n_col_v_neg = 0
        n_col_serial = n_col_r1 = 0
        # 无 ri 的列按 nchar 分类
        no_ri_len = collections.Counter()
        vneg_len = collections.Counter()
        seg_lost = 0       # 因丢号而无法定标的段数
        seg_total = 0
        # split_map 覆盖
        sz = np.load(SPLIT)
        sv_rows = set(int(x) for x in sz["spl_ri"])

        with open(a.audit, encoding="utf-8") as f:
            f.readline()
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) < 9:
                    continue
                page, ln, L, nseg = (int(p[1]), int(p[2]), int(p[4]), int(p[5]))
                n_col += 1
                seg_total += nseg
                if L <= 7:
                    n_col_r1 += 1
                else:
                    n_col_serial += 1
                ri = base_rowidx.get((page, ln))
                if ri is None:
                    n_col_no_ri += 1
                    no_ri_len[min(L, 15)] += 1
                    seg_lost += nseg
                    continue
                if ri < len(r2v):
                    if int(r2v[ri]) < 0:
                        n_col_v_neg += 1
                        vneg_len[min(L, 15)] += 1
                        seg_lost += nseg
                    elif L > 7 and ri not in sv_rows:
                        # 串列但 split_map 里没有 ⇒ 拿不到段级韵句号
                        col_stat["serial_no_sv"] += 1
                        seg_lost += nseg

        print("  审计列 %d   整列一句(R1) %d   串列 %d"
              % (n_col, n_col_r1, n_col_serial))
        print("  ★ 机制 A（列无 ri）        ：%d 列（%.2f%%）"
              % (n_col_no_ri, 100.0 * n_col_no_ri / max(1, n_col)))
        print("  ★ 机制 B（列有 ri 但 v<0）  ：%d 列（%.2f%%）"
              % (n_col_v_neg, 100.0 * n_col_v_neg / max(1, n_col)))
        print("  ★ 串列但 split_map 无该行   ：%d 列"
              % col_stat["serial_no_sv"])
        print("  ⇒ 合计拿不到韵句号的列     ：%d 列（%.2f%%）"
              % (n_col_no_ri + n_col_v_neg + col_stat["serial_no_sv"],
                 100.0 * (n_col_no_ri + n_col_v_neg
                          + col_stat["serial_no_sv"]) / max(1, n_col)))
        print("  ⇒ 这些列贡献的段数         ：%d / %d = %.2f%%"
              % (seg_lost, seg_total, 100.0 * seg_lost / max(1, seg_total)))
        print("  无 ri 列的字数分布（字数->列数，>15 合并）：%s"
              % dict(sorted(no_ri_len.items())))
        print("  v<0 列的字数分布：%s" % dict(sorted(vneg_len.items())))

    res = {"n_base_rows": n_base, "n_meta_rows": n_meta,
           "n_meta_orphan": n_meta_orphan,
           "n_base_uncovered": n_base_uncovered,
           "same_order": same_order,
           "stages": {k: {"file": v["file"], "n_rows": v["n_rows"],
                          "n_align": v["n_align"],
                          "align_pct": round(100.0 * v["n_align"]
                                             / max(1, v["n_rows"]), 3)}
                      for k, v in data.items()}}
    if a.audit and os.path.exists(a.audit):
        res["col"] = {"n_col": n_col, "n_col_no_ri": n_col_no_ri,
                      "n_col_v_neg": n_col_v_neg,
                      "n_serial_no_sv": col_stat["serial_no_sv"],
                      "seg_total": seg_total, "seg_lost": seg_lost}
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print("\n-> %s" % a.out)
    print("耗时 %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
