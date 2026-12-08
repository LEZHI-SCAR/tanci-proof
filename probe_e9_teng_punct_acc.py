# -*- coding: utf-8 -*-
"""**v3 誊印本标点的端到端准确率校验（干净基准版）**。

════════════════════════════════════════════════════════════════════
基准的三个陷阱（都是本轮实测踩出来的）
════════════════════════════════════════════════════════════════════
① **循环论证**：`load_v98_verses` 对「行末韵句」会按**弹词联体例**补标点
   （上句「，」、下句「。」），而 v3 的联配对判据**也是联体例**
   ⇒ 拿它当基准评判 v3 = 用被测对象自己的先验评判自己。
② **排印产物**：1998 排印本每行固定 28 字 = 4 韵句 ⇒ **25.1% 的韵句是行末**，
   行末韵句的标点由排版切分决定，**不可靠**
   （实测 V7「拽满彤弓展妙才」行末标「，」，按联体例应为「。」）。
③ **切分器微差**：PUNCT 集合漏一个「、」就会让含顿号的行不被切开
   ⇒ 后面**全部**索引错位（本轮踩过：差 3 条 → 676,338 条索引不符）。

⇒ 本脚本用 `lhm_v98_marked.load_v98_verses_marked` 的**干净基准**：
   `punct_file` 非空 **且** `not is_line_last`；并另报「含行末」的对照。

用法：
    D:/Python/Python314/python.exe probe_e9_teng_punct_acc.py \
        --audit work/teng3_lenient_audit.tsv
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

PUNCT = "，。？！；：、"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--label", default=None)
    a = ap.parse_args()

    t0 = time.time()
    from lhm_v98_marked import load_v98_verses_marked
    from lhm_align_dp import load_rows

    print("载入 1998 韵句（带标记）...", flush=True)
    verses = load_v98_verses_marked(verbose=True)
    n_v = len(verses)

    # ---- 基准统计 ----
    clean = {}          # v -> punct（干净基准）
    dirty = {}          # v -> punct（含行末）
    for v, (vol, txt, pu, is_last, li, si) in enumerate(verses):
        if not pu:
            continue
        dirty[v] = pu
        if not is_last:
            clean[v] = pu
    cdist = collections.Counter(clean.values())
    ddist = collections.Counter(dirty.values())
    print("  干净基准（文件内标点 + 非行末）：%d 条  分布 %s"
          % (len(clean), dict(cdist)))
    print("  含行末基准：%d 条  分布 %s" % (len(dirty), dict(ddist)))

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
                "file": p[0], "page": int(p[1]), "line": int(p[2]),
                "col": int(p[3]), "nchar": int(p[4]), "nseg": int(p[5]),
                "puncts": p[6].split("|"), "roles": p[7].split("|"),
                "text": p[8],
            })
    print("  审计表 %d 列" % len(rows_audit), flush=True)

    def evaluate(gold_map, tag):
        stat = collections.Counter()
        by_role = collections.defaultdict(lambda: [0, 0])
        conf = collections.Counter()
        samples = []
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
            # ★ 口径修正：**分母是「列」**，分子也必须是「列」。
            #   旧版分子按「段」计 ⇒ 串列（多段）一行贡献多个命中
            #   ⇒ 一致率可以 >100%（底本标点接入后实测报出 102.37%）。
            #   现在：整列**所有段**都对才算这一列命中；
            #   另外单列一个「段级」一致率，便于看内部切点。
            col_hit = 0
            seg_hit = 0
            for pt, rl, ex in zip(r["puncts"], r["roles"], exp):
                by_role[rl][1] += 1
                if pt == ex:
                    by_role[rl][0] += 1
                    stat["hit_seg"] += 1
                    seg_hit += 1
                else:
                    conf[(rl, ex, pt)] += 1
                    if len(samples) < 25 and rl in ("open", "close", "model"):
                        samples.append((rl, pt, ex, r["text"][:22], v))
            if seg_hit == len(exp):
                stat["hit"] += 1
                col_hit = 1
            stat["seg"] += len(exp)
        h, t = stat["hit"], stat["checked"]
        hs, ts = stat["hit_seg"], stat["seg"]
        print("\n──── 基准：%s ────" % tag)
        print("  可比对 %d 列（占审计列 %.1f%%），无基准 %d，段数不符 %d"
              % (t, 100.0 * t / max(1, len(rows_audit)),
                 stat["no_gold"], stat["nseg_mismatch"]))
        print("  ★ 整体标点一致率（列级，整列全对才计）：%.2f%%（%d / %d）"
              % (100.0 * h / max(1, t), h, t))
        print("    段级一致率：%.2f%%（%d / %d）"
              % (100.0 * hs / max(1, ts), hs, ts))
        role_cn = {"open": "联上句（配对→「，」）",
                   "close": "联下句（配对→「。」）",
                   "model": "未配对（模型先验）",
                   "grid": "串列内部切点（「，」）",
                   "bottom": "底本直取标点",
                   "bottom_last": "底本直取标点（行末韵句）"}
        for rl in ("open", "close", "model", "grid", "bottom", "bottom_last"):
            hh, tt = by_role[rl]
            if tt:
                print("    %-22s %5d 段  一致率 %6.2f%%"
                      % (role_cn.get(rl, rl), tt, 100.0 * hh / tt))
        for (rl, ex, pt), c in conf.most_common(6):
            print("    混淆 %-6s 底本「%s」→ v3「%s」: %d" % (rl, ex, pt, c))
        return {"tag": tag, "checked": t, "hit": h, "acc": h / max(1, t),
                "seg_checked": ts, "seg_hit": hs,
                "seg_acc": hs / max(1, ts),
                "by_role": {k: v for k, v in by_role.items()}}

    res = []
    res.append(evaluate(clean, "干净（文件内标点 + 非行末）"))
    res.append(evaluate(dirty, "含行末（对照）"))

    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump({"audit": a.audit, "label": a.label or os.path.basename(a.audit),
                       "res": res}, f, ensure_ascii=False, indent=1)
        print("\n-> %s" % a.out)
    print("耗时 %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
