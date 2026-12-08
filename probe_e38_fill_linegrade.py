# -*- coding: utf-8 -*-
"""核验：补字表 27,768 行 vs 探针 e30 的 A 级 21,348 行 —— 差异来自「行级等级」定义。

e30 的行级等级 = 该行**所有**缺字位等级的集合：
    全部 A → "A"；含 B → "B"；否则含 C → "C"
⇒ 一行若是 {A, C}（A 位可补、C 位不可补），e30 记为 "C" 行，
   但补字表**只取 A 位**⇒ 该行仍然会被补 1 个字。

本探针：对**实际被补的 27,768 行**，统计其行级等级集合分布。
"""
import argparse, collections, json, os, re, sys
import numpy as np
import opencc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.dirname(os.path.abspath(__file__))
HAN = re.compile(r"[\u4e00-\u9fff]")
_t2s = opencc.OpenCC("t2s")

from build_lhm_fill_table import (grade_misses, ALIGN_NPZ, BASE_JSON, OUT_NPZ,
                                  align_chars)
from lhm_align_dp import load_rows
from lhm_align_line import load_v98_verses

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    pages = json.load(open(BASE_JSON, encoding="utf-8"))["pages"]
    if a.limit:
        pages = pages[:a.limit]
    rows = load_rows(pages)
    verses = load_v98_verses(verbose=False)
    vtexts = [v[1] for v in verses]
    z = np.load(ALIGN_NPZ, allow_pickle=True)
    row2v = z["row2v"]

    filled = set(np.load(OUT_NPZ, allow_pickle=True)["ri"].tolist())

    stat = collections.Counter()
    line_grade_of_filled = collections.Counter()
    for ri, (txt, pi, li) in enumerate(rows):
        if ri >= len(row2v):
            break
        v = int(row2v[ri])
        if v < 0:
            continue
        a_s = _t2s.convert(txt)
        b_s = _t2s.convert(vtexts[v])
        ha, hb = HAN.findall(a_s), HAN.findall(b_s)
        if len(hb) < 7 or len(ha) >= len(hb):
            continue
        pairs, miss, wrong, extra = align_chars(a_s, b_s)
        if not miss:
            continue
        per = grade_misses(a_s, b_s, miss, pairs)
        grades = set(g for (_, g, _, _) in per)
        if grades == {"A"}:
            lg = "A"
        elif "B" in grades:
            lg = "B"
        elif "C" in grades:
            lg = "C"
        else:
            lg = "?"
        stat["row:" + lg] += 1
        if ri in filled:
            line_grade_of_filled[lg] += 1
            stat["filled_grade:" + lg] += 1


    print("=== 全书有缺字行的行级等级分布 ===")
    for k in sorted(stat):
        if k.startswith("row:"):
            print("  %-12s %d" % (k[4:], stat[k]))
    print("=== 被补字的 %d 行，其行级等级分布 ===" % len(filled))
    for k in sorted(line_grade_of_filled):
        print("  %-12s %d" % (k, line_grade_of_filled[k]))
    tot = sum(line_grade_of_filled.values())
    print("  合计 %d（补字表 %d）" % (tot, len(filled)))

if __name__ == "__main__":
    main()
