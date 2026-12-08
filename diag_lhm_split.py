# -*- coding: utf-8 -*-
"""**长行多段切分验证** —— 决定切分器该怎么写。

前一轮（`diag_lhm_longrow2.py`）的结论
------------------------------------
* 长行 40,027 个（占 7.24%），已匹配 37,190；
* 切分可行：82.5% 的长行尾段 LCS ≥ 0.50，中位 **0.800**，过 0.60 闸 86.5%；
* **99.7% 的情况（30,579/30,668）韵句 v+1 无人认领** ⇒ 切分是**纯增益**，无冲突；
* 切点偏移散布 −3..+11，固定切 p=7 只覆盖 26% ⇒ 切点必须**逐行反推**。

但那一轮用的是**单段搜索**，样例已暴露出缺陷：
  行50166 (len=20) → 切点 p=12 → V59418（LCS 0.86）
  这行其实是 **3 个韵句**（V59416 / V59417 / V59418），
  单段搜索把中间的 V59417 跳过了 ⇒ 真实切点应是 p1≈7, p2≈13。

本脚本验证三件事
----------------
① **多段 DP** 能否稳定还原 2~3 段的边界；
② 用「下一行已认领的韵句」作**硬约束**（长行吞掉的韵句必在
   (v, v_next) 开区间内）能否消除歧义；
③ 切分后是否**破坏单调性**（切出的韵句必须 < 下一行认领的韵句）。

跑法（环境 A）：
  D:/Python/Python314/python.exe diag_lhm_split.py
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
from lhm_align_row7 import T2S

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")


def lcs_bits(a, b):
    """位并行 LCS 长度（Python 大整数版，短串足够快）。

    a、b 均为 str。返回 LCS 长度。
    """
    m = len(b)
    if m == 0 or not a:
        return 0
    PM = {}
    for i, ch in enumerate(b):
        PM[ch] = PM.get(ch, 0) | (1 << i)
    mask = (1 << m) - 1
    V = mask
    for ch in a:
        U = V & PM.get(ch, 0)
        V = ((V + U) | (V - U)) & mask
    return m - bin(V).count("1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base3.json"))
    ap.add_argument("--align", default=os.path.join(OUTDIR, "line_map12mr.npz"))
    ap.add_argument("--out", default=os.path.join(BASE, "logs", "diag_split.txt"))
    ap.add_argument("--limit", type=int, default=0, help="0 = 全书")
    ap.add_argument("--dump", type=int, default=30)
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

    # ---------- 下一个已认领韵句（用于硬约束） ----------
    nxt_v = np.full(M, -1, dtype=np.int64)
    last = -1
    for ri in range(M - 1, -1, -1):
        nxt_v[ri] = last
        v = int(row2v[ri])
        if v >= 0:
            last = v

    long_rows = [ri for ri in range(M) if len(rtexts[ri]) > 7 and row2v[ri] >= 0]
    if a.limit:
        long_rows = long_rows[:a.limit]

    print("长行（已匹配）%d 个" % len(long_rows))

    # ---------- 统计 ----------
    n_split = collections.Counter()   # 切出的段数
    seg_conf = []                      # 每段的归一化 LCS
    gain_verses = 0                   # 新认领的韵句数
    mono_viol = 0                     # 破坏单调性的次数
    cut_hist = collections.Counter()  # 各段切点相对「理想 7×j」的位置
    ambiguous = 0                     # 存在并列最优的次数
    dump_list = []

    for ri in long_rows:
        row = rtexts[ri]
        v0 = int(row2v[ri])
        vnx = int(nxt_v[ri])
        # 长行能吞掉的韵句上界：v0+1 .. vnx-1（vnx = 下一行认领的韵句）
        vmax = vnx - 1 if vnx > v0 else v0 + 3
        if vmax >= n_v:
            vmax = n_v - 1
        n_cand = min(vmax - v0, 3)     # 最多切 3 段
        if n_cand < 1:
            continue
        L = len(row)

        # ---- 多段 DP ----
        # dp[i][j] = 切完 j 段、行消耗到 i 时的最大总 LCS 分
        NEG = -1
        # 段起点 i、段长 sl、目标韵句 v0+j
        best = {}
        # 第 1 段：行[0:sl] ↔ v0
        for sl in range(3, min(L, 12) + 1):
            sc = lcs_bits(row[:sl], vtexts[v0])
            best[(sl, 0)] = sc
        # 递推
        dp = {}
        for j in range(n_cand + 1):
            for i in range(0, L + 1):
                pass
        # 显式表：dp[(i, j)] = 总分
        dpt = {}
        for sl in range(3, min(L, 12) + 1):
            dpt[(sl, 0)] = (lcs_bits(row[:sl], vtexts[v0]), [(0, sl, v0)])
        for j in range(1, n_cand + 1):
            for i in range(1, L + 1):
                for sl in range(3, min(L - i, 12) + 1):
                    vv = v0 + j
                    if vv >= n_v:
                        continue
                    seg = row[i:i + sl]
                    if len(seg) < 3:
                        continue
                    sc = lcs_bits(seg, vtexts[vv])
                    prev = dpt.get((i, j - 1))
                    if prev is None:
                        continue
                    tot = prev[0] + sc
                    key = (i + sl, j)
                    if key not in dpt or tot > dpt[key][0]:
                        dpt[key] = (tot, prev[1] + [(i, i + sl, vv)])
        # 终态：整行被覆盖
        cands = [(sc, path) for (i, j), (sc, path) in dpt.items()
                 if j >= 1 and i == L]
        if not cands:
            continue
        mx = max(sc for sc, _ in cands)
        tops = [(sc, path) for sc, path in cands if sc == mx]
        if len(tops) > 1:
            ambiguous += 1
        sc, path = tops[0]
        nseg = len(path)
        n_split[nseg] += 1
        # 归一化得分
        for (i0, i1, vv) in path:
            seg = row[i0:i1]
            seg_conf.append(lcs_bits(seg, vtexts[vv]) / float(min(len(seg), len(vtexts[vv]))))
            cut_hist[(nseg, i0 - 7 * path.index((i0, i1, vv)))] += 1
        gain_verses += nseg - 1

        # ---- 单调性检查 ----
        # 切出的最后一个韵句必须 < 下一行认领的韵句
        lastv = path[-1][2]
        if vnx > 0 and lastv >= vnx:
            mono_viol += 1

        if len(dump_list) < a.dump and len(dump_list) % max(1, len(long_rows) // a.dump) == 0:
            dump_list.append((ri, v0, vnx, path, row))

    sc = np.array(seg_conf)
    print("\n===== 多段 DP 结果 =====")
    print("切分段数分布：%s" % dict(sorted(n_split.items())))
    print("切分成功率：%d / %d（%.1f%%）" % (sum(n_split.values()), len(long_rows),
                                          100.0 * sum(n_split.values()) / max(1, len(long_rows))))
    print("每段归一化 LCS：中位 %.3f 均值 %.3f 过0.60闸 %.1f%% 过0.80闸 %.1f%%"
          % (float(np.median(sc)), float(sc.mean()),
             100.0 * float(np.mean(sc >= 0.60)), 100.0 * float(np.mean(sc >= 0.80))))
    print("新增认领韵句：%d 条" % gain_verses)
    print("破坏单调性的切分：%d 处 %s"
          % (mono_viol, "✓" if mono_viol == 0 else "✗ 需加约束"))
    print("并列最优（有歧义）：%d" % ambiguous)
    print("\n切点位置分布（相对理想 7×段序）：")
    for k in sorted(cut_hist):
        print("   %s : %d" % (str(k), cut_hist[k]))

    print("\n===== 样例 =====")
    for ri, v0, vnx, path, row in dump_list[:a.dump]:
        print("行%-7d len=%d → V%d （下一行认领 V%d）" % (ri, len(row), v0, vnx))
        print("   行文 : %s" % row[:40])
        for (i0, i1, vv) in path:
            print("   段[%2d:%2d] → V%-7d  LCS=%.2f  「%s」 vs 「%s」"
                  % (i0, i1, vv, lcs_bits(row[i0:i1], vtexts[vv]) / max(1, min(i1 - i0, len(vtexts[vv]))),
                     row[i0:i1], vtexts[vv]))


if __name__ == "__main__":
    main()
