# -*- coding: utf-8 -*-
"""**「底本直取标点」方案的独立校验**（不依赖被测基准）。

════════════════════════════════════════════════════════════════════
为什么要这个脚本
════════════════════════════════════════════════════════════════════
`probe_e9_teng_punct_acc.py` 报出「干净基准 100.00%」——**那是循环论证**：
  * 基准 = 1998 排印本韵句的**文件内真实标点**；
  * 生产端（`--bottom-punct auto`）**直接抄同一个来源**；
  ⇒ 一致率必然 100%，**验不出任何东西**。

它只能验出**管道**对不对：若行下标错位、韵句取错、基准表建错，
抄到的标点就会来自别的韵句 ⇒ 一致率会掉下来。管道已验过（100%）。

**真正没被验证的是**：这一行（列）**本来就该**对应那个韵句吗？
也就是**对齐表本身对不对**。

⇒ 本脚本做**独立**校验：不看标点，只看**文本**。
  对每个列，取「对齐表给它的韵句」的文本，与该列的誊印文本比相似度；
  再取**错一位**的韵句（v+1 / v−1）做对照组。
  * 若对齐正确 ⇒ 相似度分布应明显高于对照组；
  * 若对齐是乱的 ⇒ 两者分布应重合。

相似度口径用 **LCS 长度 ÷ 短串长度**（保序、容丢字，与工程内既有口径一致）。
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

HAN = re.compile(r"[㐀-䶿一-鿿]")


def lcs_len(a, b):
    """最长公共子序列长度（O(len(a)*len(b)) 的滚动数组版）。"""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0] * (len(b) + 1)
        for j, cb in enumerate(b, 1):
            if ca == cb:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = cur[j - 1] if cur[j - 1] >= prev[j] else prev[j]
        prev = cur
    return prev[-1]


def sim(a, b):
    """LCS 长度 ÷ 短串长度。"""
    if not a or not b:
        return 0.0
    return lcs_len(a, b) / float(min(len(a), len(b)))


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
        for ri in seg_of_row:
            seg_of_row[ri].sort()
    seg_verses = seg_of_row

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
                "text": "".join(HAN.findall(p[8])),
            })
    print("  审计表 %d 列" % len(rows_audit), flush=True)

    # 对齐组：sim(列文本, 对齐韵句文本)
    # 对照组：sim(列文本, 错一位韵句文本)
    buckets = collections.defaultdict(list)
    stat = collections.Counter()
    n_ok = 0
    for r in rows_audit:
        ri = rowidx.get((r["page"], r["line"]))
        if ri is None:
            stat["no_row"] += 1
            continue
        v = int(row2v[ri])
        if v < 0:
            stat["no_align"] += 1
            continue
        if r["nseg"] > 1 and ri in seg_verses:
            vs = [vv for (_, _, vv) in seg_verses[ri]]
        else:
            vs = [v]
        if len(vs) != r["nseg"]:
            stat["nseg_mismatch"] += 1
            continue
        # 用**首段**文本对**首段**韵句（串列内部切点另算）
        a_txt = r["text"]
        b_txt = "".join(HAN.findall(verses[vs[0]][1]))
        if not a_txt or not b_txt:
            continue
        role = r["roles"][0]
        s_hit = sim(a_txt, b_txt)
        # 对照：错一位
        ctrl = []
        for dv in (-1, 1):
            vv = vs[0] + dv
            if 0 <= vv < len(verses):
                t = "".join(HAN.findall(verses[vv][1]))
                if t:
                    ctrl.append(sim(a_txt, t))
        if not ctrl:
            continue
        n_ok += 1
        buckets[role].append((s_hit, sum(ctrl) / len(ctrl)))

    print("\n  参与校验 %d 列" % n_ok)
    print("  %-14s %6s %8s %8s %8s %8s" %
          ("role", "列数", "对齐中位", "对照中位", "差值", "≥0.6占比"))
    out = {}
    for role, lst in sorted(buckets.items()):
        if not lst:
            continue
        a_vals = sorted(x for x, _ in lst)
        c_vals = sorted(y for _, y in lst)
        am = a_vals[len(a_vals) // 2]
        cm = c_vals[len(c_vals) // 2]
        good = sum(1 for x in a_vals if x >= 0.6) / len(a_vals)
        print("  %-14s %6d %8.3f %8.3f %+8.3f %7.1f%%"
              % (role, len(lst), am, cm, am - cm, 100 * good))
        out[role] = {"n": len(lst), "align_median": am, "ctrl_median": cm,
                     "good_rate": good}

    # 结论判定
    print("\n  判定：若「对齐中位 − 对照中位」显著 > 0 ⇒ 对齐表有效，"
          "底本直取标点可用。")
    ok = all(v["align_median"] - v["ctrl_median"] > 0.15
             for v in out.values() if v["n"] >= 30)
    print("  结论：%s" % ("**通过** —— 对齐表有效" if ok else "★ 未通过，需复核"))
    print("耗时 %.0fs" % (time.time() - t0))

    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump({"by_role": out, "checked": n_ok, "pass": bool(ok)},
                      f, ensure_ascii=False, indent=1)
        print("-> %s" % a.out)


if __name__ == "__main__":
    main()
