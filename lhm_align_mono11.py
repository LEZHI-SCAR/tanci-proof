# -*- coding: utf-8 -*-
"""v11 对齐结果的**全局单调化**后处理（按内容顺序）。

为什么要按「内容顺序」
----------------------
影印本册66与册67**物理装订错序**（§3.19）：册66 的内容在 1998 卷133~134，
册67 的内容在卷131~132。因此在**物理行序**下，
册67 的每一行（V246,425..250,184）都落在册66 的行（V250,578..254,157）之后 ⇒
若按物理行序做单调化，会把**册67 的约 3,200 行整册删光**。

正确做法：单调化在**内容顺序**（按实测 v 排序的册序）下进行，
此时除了册边界的轻微重叠外，序列本身是单调的。
输出仍按**原行号**存放（`row2v` 的语义不变）。

复核时应看到两个不同的数字：
  * 内容顺序违例 = 0（真·错误）
  * 物理顺序违例 = 1（**装订错序本身，是事实，不应抹掉**）

册内倒序册的豁免（★ 2026-10-30 v12 追加）
------------------------------------------
册77 是**册内整册倒序**（§3.20），其行序与韵句序天然相反：
    行 243,944「千方百计进皇宫」↔ V290,094
    行 244,204「孤今要去更衣服」↔ V289,725
行号递增而韵句号**递减** ⇒ 对齐结果在物理序上必然单调违例 ~1,205 处。
这些违例是**装帧事实**，不是错误 ⇒ 单调化必须**豁免**倒序册，
否则会把该册全部正确匹配行删光（v11 未豁免 → 册77 只有 36.8% 命中，
且方向还是错的 —— 它把倒序当正序对齐，得到一条「看起来单调」的假路径）。

两类剔除
--------
  ① **卷标韵句被认领**：1998 侧「第X卷」卷标韵句（3,266 条）是版式标记，
     誊印本无对应物 → 剔除这些行。
  ② **相邻行映射到同一韵句 / 倒退**：DP 回溯在册边界处的轻微抖动。

输出：line_map11.npz -> line_map11m.npz（不覆盖原表）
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

RE_VOLMARK = re.compile(
    r"^第[0-9０-９零〇○一二三四五六七八九十百千万萬廿卅兩两"
    r"壹贰叁肆伍陆柒捌玖拾佰仟]*卷$")

RE_MARK_ROW = re.compile(
    r"^第[0-9０-９零〇○一二三四五六七八九十百千万萬廿卅兩两"
    r"壹贰叁肆伍陆柒捌玖拾佰仟]*[卷巻冊册回巷州珊蕾拳壶春琴奏界长世中套巨叁弍]$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base3.json"))
    ap.add_argument("--align", default=os.path.join(OUTDIR, "line_map11.npz"))
    ap.add_argument("--anchor", default=os.path.join(OUTDIR, "vol_anchor8.json"))
    ap.add_argument("--out", default=os.path.join(OUTDIR, "line_map11m.npz"))
    ap.add_argument("--report", default=os.path.join(BASE, "logs", "lhm_align_mono11_report.json"))
    ap.add_argument("--reverse-vols", default="77",
                    help="**册内倒序**的册号（逗号分隔）。"
                         "这些册的行序与韵句序天然相反（§3.20）——"
                         "单调化**必须豁免**它们，否则会把全部正确匹配行删光。")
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

    # ---- 内容顺序：从先验锚点按 v 升序取各册行区间 ----
    anchors = json.load(open(a.anchor, encoding="utf-8"))
    vol_ranges = []
    for f, info in anchors.items():
        if "附册" in f:
            continue
        vol_ranges.append((float(info["v"]), int(info["r0"]), int(info["r1"]), info.get("vol")))
    vol_ranges.sort()
    content_rows = []
    row_vol = np.full(M, -1, dtype=np.int32)
    for v, r0, r1, num in vol_ranges:
        content_rows.extend(range(r0, r1))
        row_vol[r0:r1] = num
    print("内容顺序：%d 册 / %d 行" % (len(vol_ranges), len(content_rows)))

    rev_vols = set()
    for x in (a.reverse_vols or "").split(","):
        x = x.strip()
        if x:
            rev_vols.add(int(x))
    is_rev_row = np.isin(row_vol, list(rev_vols)) if rev_vols else np.zeros(M, dtype=bool)
    print("册内倒序册（单调化豁免）：%s  共 %d 行"
          % (sorted(rev_vols) if rev_vols else "无", int(is_rev_row.sum())))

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

    # ---- pass 2：全局单调化（在**内容顺序**下）----
    #   「逐行不牵连式撤销」：撤销违例行时 **prev_v 不更新**。
    #   （曾试过「按重叠量裁剪」「整段撤销」「TOL 容差」三版，
    #     分别误删 12,708 / 142,598 / 147,457 行。）
    prev_v = -1
    dropped_mono = 0
    viol_rows = []
    n_rev_exempt = 0
    for ri in content_rows:
        v = int(row2v[ri])
        if v < 0:
            continue
        if is_rev_row[ri]:
            # ★ 册内倒序册：行序与韵句序天然相反，是**事实**
            #   （册77 实测：行 243,944「千方百计进皇宫」↔V290,094、
            #     行 244,204「孤今要去更衣服」↔V289,725，行号递增而韵句号递减）
            #   → 不做单调撤销，也不参与 prev_v 基准
            n_rev_exempt += 1
            continue
        if v <= prev_v:
            viol_rows.append((ri, v, prev_v))
            if v2row[v] == ri:
                v2row[v] = -1
            row2v[ri] = -1
            vconf[ri] = -1.0
            dropped_mono += 1
            # ★ prev_v **不更新**：违例行是离群点，不该改变基准
        else:
            prev_v = v

    # ---- 复核：内容顺序 vs 物理顺序 ----
    #   内容顺序违例：**排除**倒序册内部（那是有意为之的装帧事实）
    seq_c = row2v[content_rows]
    cc = content_rows
    keep = [i for i, ri in enumerate(cc) if not is_rev_row[ri]]
    seq_c = row2v[[cc[i] for i in keep]]
    seq_c = seq_c[seq_c >= 0]
    dec_content = int((np.diff(seq_c) <= 0).sum())
    seq_p = row2v[row2v >= 0]
    dec_physical = int((np.diff(seq_p) <= 0).sum())
    dup = int((np.diff(seq_p) == 0).sum())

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
    print("倒序册豁免行：%d" % n_rev_exempt)
    print("内容顺序违例：%d 处 %s" % (dec_content, "✓" if dec_content == 0 else "✗"))
    print("物理顺序违例：%d 处 %s（预期 = 装订错序 1 处 + 倒序册 %s 内部的倒序）"
          % (dec_physical, "✓" if dec_physical <= 1 else "（装帧事实，非错误）",
             sorted(rev_vols) if rev_vols else "无"))
    print("命中行 %d / %d（%.2f%%），认领韵句 %d / %d（%.2f%%）"
          % (int((row2v >= 0).sum()), M, 100.0 * (row2v >= 0).sum() / M,
             int((v2row >= 0).sum()), n_v, 100.0 * (v2row >= 0).sum() / n_v))
    low = [p for p in per_vol if p["n"] > 500 and p["hit"] / p["n"] < 0.90]
    print("命中率 <90%% 的册：%d" % len(low))
    for p in low[:14]:
        print("   %-26s 行%5d 命中%5d (%.1f%%)"
              % (p["f"][:26], p["n"], p["hit"], 100.0 * p["hit"] / p["n"]))
    print("-> %s" % a.out)
    with open(a.report, "w", encoding="utf-8") as fh:
        json.dump({"mark_text": n_mark_text, "mark_verse": n_mark_verse,
                   "mono_dropped": dropped_mono,
                   "rev_exempt_rows": n_rev_exempt,
                   "rev_vols": sorted(rev_vols),
                   "mono_violations_content_order": dec_content,
                   "mono_violations_physical_order": dec_physical,
                   "dup": dup,
                   "hit": int((row2v >= 0).sum()), "rows": M,
                   "claimed": int((v2row >= 0).sum()), "verses": n_v,
                   "viol_rows": viol_rows[:50],
                   "per_vol": per_vol}, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
