# -*- coding: utf-8 -*-
"""**探针：串列内部切点 / 模型先验段改用「行末底本标点」的 A/B 模拟**

════════════════════════════════════════════════════════════════════
问题
════════════════════════════════════════════════════════════════════
`build_lhm_teng3.py` 的 `verse_punct` **只收「非行末」韵句的标点**
⇒ 串列内部切点（`grid`）与模型先验（`model`）段拿不到底本标点
⇒ 内部切点一律落「，」，而这些韵句在底本里 **89.4% 是「。」**
（行末标点分布实测）⇒ 全书 `grid` 段一致率仅 **1.15%**。

先决条件（已独立验证，`probe_e14_last_punct.py`）：
**行末标点 93.93% 可信**（同文本在行末/非行末交叉验证 3,018/3,213 一致）。

本脚本**不重跑生产**，直接模拟改造后的标注规则，量：
  ① 改造后各 role 的段数分布；
  ② **含行末基准**下各 role 的一致率（这是有信息量的那一张表）；
  ③ 干净基准下可比对列数会怎么变（口径说明用）。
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
ALIGN = os.path.join(BASE, "work", "lhm_align_page", "line_map12mr.npz")
SPLIT = os.path.join(BASE, "work", "lhm_align_page", "split_map.npz")
BASE3 = os.path.join(BASE, "work", "lhm_teng_base3.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--label", default=None)
    a = ap.parse_args()
    t0 = time.time()

    from lhm_v98_marked import load_v98_verses_marked
    from lhm_align_dp import load_rows

    verses = load_v98_verses_marked(verbose=True)
    clean_punct = {}
    all_punct = {}
    for vv, item in enumerate(verses):
        pf = item[2]
        if pf:
            all_punct[vv] = pf
            if not item[3]:
                clean_punct[vv] = pf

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
                "text": p[8],
            })
    print("  审计表 %d 列" % len(rows_audit), flush=True)

    def simulate(use_last, gold_map, tag):
        """use_last=True ⇒ 允许用行末底本标点；否则只用干净底本标点。"""
        stat = collections.Counter()
        by_role = collections.defaultdict(lambda: [0, 0])
        for r in rows_audit:
            ri = rowidx.get((r["page"], r["line"]))
            if ri is None:
                stat["no_row"] += 1
                continue
            v = int(row2v[ri])
            if v < 0:
                stat["no_align"] += 1
                continue
            if r["nseg"] > 1 and ri in seg_of_row:
                vs = [vv for (_, _, vv) in sorted(seg_of_row[ri])]
            else:
                vs = [v]
            if len(vs) != r["nseg"]:
                stat["nseg_mismatch"] += 1
                continue
            exp = [gold_map.get(vv, "") for vv in vs]
            if not all(e for e in exp):
                stat["no_gold"] += 1
                continue
            stat["checked"] += 1
            col_hit = 0
            seg_hit = 0
            for si, (ex, old_pt, old_rl) in enumerate(
                    zip(exp, r["puncts"], r["roles"])):
                # —— 模拟新规则 ——
                if old_rl == "bottom":
                    new_pt, new_rl = old_pt, "bottom"
                else:
                    pv = clean_punct.get(vs[si])
                    if pv:
                        new_pt, new_rl = pv, "bottom"
                    elif use_last:
                        pv = all_punct.get(vs[si])
                        if pv:
                            new_pt, new_rl = pv, "bottom_last"
                        else:
                            new_pt, new_rl = old_pt, old_rl
                    else:
                        new_pt, new_rl = old_pt, old_rl
                by_role[new_rl][1] += 1
                if new_pt == ex:
                    by_role[new_rl][0] += 1
                    stat["hit_seg"] += 1
                    seg_hit += 1
                if seg_hit == len(exp):
                    stat["hit"] += 1
            stat["seg"] += len(exp)
        h, t = stat["hit"], stat["checked"]
        hs, ts = stat["hit_seg"], stat["seg"]
        print("\n──── 基准：%s ｜ 规则：%s ────" % (tag, "允许行末标点" if use_last else "仅干净标点"))
        print("  可比对 %d 列（占审计列 %.1f%%），无基准 %d，段数不符 %d"
              % (t, 100.0 * t / max(1, len(rows_audit)),
                 stat["no_gold"], stat["nseg_mismatch"]))
        print("  ★ 列级一致率：%.2f%%（%d / %d）" % (100.0 * h / max(1, t), h, t))
        print("    段级一致率：%.2f%%（%d / %d）" % (100.0 * hs / max(1, ts), hs, ts))
        cn = {"bottom": "底本直取（干净）", "bottom_last": "底本直取（行末）",
              "model": "模型先验", "grid": "网格切点", "open": "联上句", "close": "联下句"}
        for rl in ("bottom", "bottom_last", "model", "grid", "open", "close"):
            hh, tt = by_role[rl]
            if tt:
                print("    %-20s %7d 段  一致率 %6.2f%%"
                      % (cn.get(rl, rl), tt, 100.0 * hh / tt))
        return {"checked": t, "hit": h, "acc": h / max(1, t),
                "seg_checked": ts, "seg_hit": hs, "seg_acc": hs / max(1, ts),
                "by_role": {k: v for k, v in by_role.items()}}

    res = {}
    for use_last in (False, True):
        for tag, gold in (("干净（排除行末）", clean_punct),
                          ("含行末（对照）", all_punct)):
            key = ("last" if use_last else "clean") + "|" + tag
            res[key] = simulate(use_last, gold, tag)

    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump({"audit": a.audit, "label": a.label or "", "res": res},
                      f, ensure_ascii=False, indent=1)
        print("\n-> %s" % a.out)
    print("耗时 %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
