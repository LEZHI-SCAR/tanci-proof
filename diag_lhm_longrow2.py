# -*- coding: utf-8 -*-
"""**长行结构解剖** —— 判定「切分」到底是修复还是制造错配。

背景
----
`build_codes` 用 `list(s)[:7]` 把誊印行截到 7 字（韵句长度），
所以 11~22 字的长行只有**前 7 字**进了比较，后面的韵句内容从未参与比对。
后果：长行 conf 中位 0.571（短行 0.714~0.833），第 2、3 个韵句的异文全丢。

必须先回答的问题
----------------
长行 ri 认领韵句 v 之后，**韵句 v+1 归谁**？
  (A) v+1 被下一个物理行 ri+1 认领  → 那么长行的尾巴和 ri+1 是**重复内容**，
      切分就会造成一对二、必须撤销 ri+1 的匹配。
  (B) v+1 无人认领（补行）          → 切分是**纯增益**，直接把尾巴还给 v+1。
  (C) v+1 被 ri+1 认领但 ri+1 的内容其实对应 v+2 → 说明对齐链**已经系统性错位一格**，
      切分能顺带纠正。

本脚本对全书长行逐条判定 (A)/(B)/(C)，并量化：
  * 尾巴段对 v+1 的 LCS 得分（切分可行性）
  * 若能切，v+1 当前主人的匹配得分（冲突强度）
  * 最优切点相对 p=7 的偏移分布
  * 切点处是否落在「韵句边界」（v+1 首字）

跑法（环境 A）：
  D:/Python/Python314/python.exe diag_lhm_longrow2.py
"""
import os
import sys
import json
import argparse
import collections

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_dp import load_rows
from lhm_align_line import load_v98_verses
from lhm_align_row7 import build_codes, T2S

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")
HAN = None


def lcs_len(a, b):
    """朴素 LCS 长度（字符串）。"""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = cur[j - 1] if cur[j - 1] >= prev[j] else prev[j]
        prev = cur
    return prev[len(b)]


def lcs_ratio(a, b):
    if not a or not b:
        return 0.0
    return lcs_len(a, b) / float(min(len(a), len(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base3.json"))
    ap.add_argument("--align", default=os.path.join(OUTDIR, "line_map12mr.npz"))
    ap.add_argument("--out", default=os.path.join(BASE, "logs", "diag_longrow2.txt"))
    ap.add_argument("--dump", type=int, default=40)
    a = ap.parse_args()

    verses = load_v98_verses(verbose=False)
    vtexts = [T2S.convert(v[1]) for v in verses]
    n_v = len(vtexts)

    d = json.load(open(a.base, encoding="utf-8"))
    rows = load_rows(d["pages"])
    rtexts = [T2S.convert(r[0]) for r in rows]
    M = len(rtexts)

    z = np.load(a.align)
    row2v = z["row2v"]
    v2row = z["v2row"]
    vconf = z["vconf"] if "vconf" in z.files else np.full(M, -1.0, dtype=np.float32)

    # ---------- 长行清单 ----------
    long_rows = [ri for ri in range(M) if len(rtexts[ri]) > 7]
    matched = [ri for ri in long_rows if row2v[ri] >= 0]
    print("誊印行总数 %d" % M)
    print("长行（>7 字）%d 个，占 %.2f%%" % (len(long_rows), 100.0 * len(long_rows) / M))
    print("  其中已匹配 %d（%.1f%%），未匹配 %d"
          % (len(matched), 100.0 * len(matched) / max(1, len(long_rows)),
             len(long_rows) - len(matched)))
    lens = collections.Counter(len(rtexts[ri]) for ri in long_rows)
    print("  长度分布：%s" % dict(sorted(lens.items())))

    # ---------- conf 对比 ----------
    def conf_stats(idxs, tag):
        cs = [float(vconf[ri]) for ri in idxs if ri < len(vconf) and vconf[ri] >= 0]
        if not cs:
            print("  %s：无" % tag)
            return
        cs = np.array(cs)
        print("  %-10s n=%-7d conf 中位 %.3f 均值 %.3f 过0.60闸 %.1f%%"
              % (tag, len(cs), float(np.median(cs)), float(cs.mean()),
                 100.0 * float(np.mean(cs >= 0.60))))

    short_rows = [ri for ri in range(M) if len(rtexts[ri]) <= 7 and row2v[ri] >= 0]
    print("\nconf 对比：")
    conf_stats(short_rows, "短行")
    conf_stats(matched, "长行")

    # ---------- 逐条解剖 ----------
    kinds = collections.Counter()
    off_hist = collections.Counter()
    tail_scores = []
    conflict_scores = []
    cut_ok = 0
    samples = []
    step = max(1, len(matched) // max(1, a.dump))

    for ri in matched:
        v = int(row2v[ri])
        if v < 0 or v + 1 >= n_v:
            continue
        row = rtexts[ri]
        v1 = v + 1

        # 尾巴段最佳切点：row[p:p+7] 对 v1
        best = (-1.0, -1, -1)
        for p in range(4, max(5, len(row) - 3)):
            seg = row[p:p + 7]
            if len(seg) < 4:
                continue
            for k in (1, 2):
                vv = v + k
                if vv >= n_v:
                    continue
                sc = lcs_ratio(seg, vtexts[vv])
                if sc > best[0]:
                    best = (sc, p, vv)
        tsc, p, vv = best
        if tsc < 0.50:
            continue
        cut_ok += 1
        off_hist[p - 7] += 1
        tail_scores.append(tsc)

        # v+1 当前的主人
        r1 = int(v2row[v1])
        if r1 < 0:
            kinds["B_v1无人认领"] += 1
        else:
            # r1 的内容对 v+1 的得分（用整行）
            c1 = lcs_ratio(rtexts[r1][:7], vtexts[v1])
            conflict_scores.append(c1)
            # r1 的内容其实更像 v+2 吗？
            c2 = lcs_ratio(rtexts[r1][:7], vtexts[min(vv + 1, n_v - 1)])
            if c2 > c1 + 0.05:
                kinds["C_链已错位一格"] += 1
            elif c1 > tsc:
                kinds["A_下移行重复内容"] += 1
            else:
                kinds["A2_冲突但尾巴更强"] += 1
        if len(samples) < a.dump and step > 1 and (ri % step == 0):
            samples.append((ri, v, p, vv, tsc, r1))

    print("\n===== 结构判定（切分可行性的前提）=====")
    for k, c in kinds.most_common():
        print("  %-22s %d" % (k, c))
    print("  尾巴段 LCS ≥0.50 的长行：%d / %d（%.1f%%）"
          % (cut_ok, len(matched), 100.0 * cut_ok / max(1, len(matched))))
    if tail_scores:
        ts = np.array(tail_scores)
        print("  尾巴段 LCS：中位 %.3f 均值 %.3f 过0.60闸 %.1f%%"
              % (float(np.median(ts)), float(ts.mean()),
                 100.0 * float(np.mean(ts >= 0.60))))
    if conflict_scores:
        cs = np.array(conflict_scores)
        print("  冲突方（v+1 现有主人）得分：中位 %.3f" % float(np.median(cs)))
    print("  最优切点偏移分布（相对 p=7）：%s" % dict(sorted(off_hist.items())))

    print("\n===== 样例 =====")
    for ri, v, p, vv, tsc, r1 in samples[:20]:
        print("  行%-7d (len=%d) → V%d" % (ri, len(rtexts[ri]), v))
        print("      行文   : %s" % rtexts[ri][:40])
        print("      V%-6d: %s" % (v, vtexts[v][:20]))
        print("      尾段 p=%d → V%d  LCS=%.2f" % (p, vv, tsc))
        print("      V%-6d: %s   现有主人行%d"
              % (vv, vtexts[vv][:20], r1))
        if r1 >= 0:
            print("      主人行 : %s" % rtexts[r1][:30])


if __name__ == "__main__":
    main()
