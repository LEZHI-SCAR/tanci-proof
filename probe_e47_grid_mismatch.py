# -*- coding: utf-8 -*-
"""E-47 R2 串列段「边界错配 ⇒ 底本标点张冠李戴」的验证。

════════════════════════════════════════════════════════════════════
E-46 发现的疑点
--------------
生产端对 R2（>7 格）串列的处理：

    segs  = grid_spans(L)            ← 按 7 格网格切段
    vlist = [v for (_,_,v) in sv]    ← 按**段序号**取步骤 F 的韵句号
    配对条件：len(sv) == len(segs)    ← **只比段数，不比边界**

E-46 实测：R2 有 sv 记录的 25,708 列里，**16,498 列（64.2%）段数相等但边界不同**。
例：L=13，grid 切 (0,7)(7,13)，sv 切 (0,6)(6,13) ⇒
    grid 段 0（7 字）被赋予了 sv 段 0（6 字）对应的韵句号 ⇒ **标点取自另一个韵句**。

这批段在审计表里的 role 是 `bottom` / `bottom_last`
⇒ **表面看是"底本直取"，实际可能取错**，而且量级（36,346 段 = 全书 5.99%）
远超兜底段本身（73,734 段 = 12.14%）。

════════════════════════════════════════════════════════════════════
本探针做什么
------------
用**内容比对**独立验证：对每个 R2 列的每个 grid 段，
  A_i = grid 段 i 的列文本（按 grid 切点从整列文本切出）
  V_i = 底本韵句 v[si] 的文本
  V_j = 底本韵句 v[j] 的文本（j 在该列所有候选韵句里）

问：A_i 的最佳匹配是 V_i 吗？
  * 边界**相符**的列 → 应当是 V_i（对照组）
  * 边界**不符**的列 → 若最佳匹配是别的 V_j ⇒ **张冠李戴坐实**

匹配度量：**对位一致率**（逐格比，不许跳格）——
★ 记忆教训 #56：用 LCS 会造出 44% 的假平手，必须用对位一致率。

字形口径：底本与 OCR 繁简高度混用 ⇒ 两侧统一 opencc t2s 再比。
"""
import os
import re
import sys
import json
import time
import collections

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

ALIGN_NPZ = os.path.join(BASE, "work", "lhm_align_page", "line_map12mr.npz")
SPLIT_NPZ = os.path.join(BASE, "work", "lhm_align_page", "split_map.npz")
AUDIT = os.path.join(BASE, "work", "teng3_full_fill_audit.tsv")

# ★★★ 切分函数**直接 import 生产脚本** —— 不另写实现。
#   教训 #23：自写版（曾把 MIN_SEG 写成 3，生产是 4）会造出假结论。
import build_lhm_teng3 as PROD

grid_spans = PROD.grid_spans          # 生产端 R2 切段（7 格网格 + 末段<4 并入）
split_long_by_grid = PROD.split_long_by_grid
VERSE_LEN = PROD.VERSE_LEN
MIN_SEG = PROD.MIN_SEG

HAN = re.compile(r"[\u4e00-\u9fff]")


def pos_rate(a, b):
    """**对位一致率**：逐格比 a[i] 与 b[i]，不许跳格。
    分母用 min(len) —— 长度不同表示至少一方缺字。
    """
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    same = sum(1 for i in range(n) if a[i] == b[i])
    return same / n


def main():
    t0 = time.time()
    print("载入对齐/切分表 …", flush=True)
    z = np.load(ALIGN_NPZ)
    row2v = z["row2v"]
    rowmeta = z["rowmeta"]
    rowidx = {}
    for ri in range(len(rowmeta)):
        rowidx[(int(rowmeta[ri][0]), int(rowmeta[ri][1]))] = ri
    sz = np.load(SPLIT_NPZ)
    seg_verses = collections.defaultdict(list)
    for k in range(len(sz["spl_ri"])):
        ri = int(sz["spl_ri"][k])
        seg_verses[ri].append((int(sz["spl_off"][k][0]), int(sz["spl_off"][k][1]),
                                int(sz["spl_v"][k])))
    for ri in seg_verses:
        seg_verses[ri].sort()
    print("  对齐行 %d | 有切点行 %d" % (len(rowidx), len(seg_verses)), flush=True)

    print("载入底本韵句 …", flush=True)
    from opencc import OpenCC
    cc = OpenCC("t2s")
    # ★ 磁盘缓存：底本韵句切分耗时随系统负载在 5~200s 间波动 ⇒ 缓存后秒开
    CACHE = os.path.join(BASE, "work", "_v98_verses_cache.npz")
    if os.path.exists(CACHE):
        cz = np.load(CACHE, allow_pickle=True)
        vtext = list(cz["vtext"]); vpunct = list(cz["vpunct"])
        vlast = list(cz["vlast"]); vtext_s = list(cz["vtext_s"])
        print("  命中缓存：%d 条" % len(vtext), flush=True)
    else:
        from lhm_v98_marked import load_v98_verses_marked
        verses = load_v98_verses_marked()
        vtext = [it[1] for it in verses]
        vpunct = [it[2] for it in verses]
        vlast = [it[3] for it in verses]
        print("  韵句 %d 条（%.1fs）" % (len(verses), time.time() - t0), flush=True)
        print("字形归一（opencc t2s）…", flush=True)
        vtext_s = [cc.convert(t) for t in vtext]
        np.savez_compressed(CACHE, vtext=np.array(vtext, dtype=object),
                            vpunct=np.array(vpunct, dtype=object),
                            vlast=np.array(vlast, dtype=bool),
                            vtext_s=np.array(vtext_s, dtype=object))
        print("  已写缓存（%.1fs）" % (time.time() - t0), flush=True)

    # ---------- 统计 ----------
    stat = collections.Counter()
    # 边界不符的列：grid 段 i 的最佳匹配韵句是否 == v[si]
    best_is_si = 0
    best_not_si = 0
    best_none = 0
    rate_to_si = []          # A_i vs V_i 的对位一致率
    rate_to_best = []        # A_i vs 最佳匹配 V_j
    mismatch_samples = []

    # 对照组：边界相符的列
    ctrl_best_is_si = 0
    ctrl_best_not_si = 0
    ctrl_rate_to_si = []

    ncols = 0
    t2 = time.time()
    with open(AUDIT, encoding="utf-8", errors="replace") as f:
        f.readline()
        for ln in f:
            q = ln.rstrip("\n").split("\t")
            if len(q) < 9:
                continue
            pi = int(q[1])
            li = int(q[2])
            L = int(q[4])
            nseg = int(q[5])
            text = q[8]
            if nseg < 2:
                continue
            ncols += 1
            ri = rowidx.get((pi, li))
            if ri is None:
                continue
            sv = seg_verses.get(ri)
            if not sv or len(sv) != nseg:
                continue
            gsp = grid_spans(L)
            sv_sp = [(s, e) for (s, e, _v) in sv]
            same_boundary = (gsp == sv_sp)
            stat["R2_有sv且段数等"] += 1
            stat["R2_边界相符" if same_boundary else "R2_边界不符"] += 1

            han = HAN.findall(text)
            if len(han) != L:
                stat["列文本长度与nchar不符_跳过"] += 1
                continue

            # 该列的候选韵句（sv 给的）＋它们附近的韵句（覆盖张冠李戴目标）
            vlist = [v for (_s, _e, v) in sv]
            cand = []
            for v in vlist:
                for dv in range(-3, 4):
                    vv = v + dv
                    if 0 <= vv < len(vtext_s) and vtext_s[vv]:
                        cand.append(vv)
            cand = sorted(set(cand))

            for si, (s0, s1) in enumerate(gsp):
                if si >= len(vlist):
                    break
                A = cc.convert("".join(han[s0:s1]))
                if not A:
                    continue
                v_si = vlist[si]
                V_si = vtext_s[v_si] if 0 <= v_si < len(vtext_s) else ""
                r_si = pos_rate(A, V_si) if V_si else 0.0

                # 最佳匹配
                best_v = None
                best_r = -1.0
                for vv in cand:
                    V = vtext_s[vv]
                    if not V:
                        continue
                    r = pos_rate(A, V)
                    if r > best_r:
                        best_r = r
                        best_v = vv
                if best_r <= 0:
                    best_none += 1 if not same_boundary else 0
                    continue

                if same_boundary:
                    ctrl_rate_to_si.append(r_si)
                    if best_v == v_si:
                        ctrl_best_is_si += 1
                    else:
                        ctrl_best_not_si += 1
                else:
                    rate_to_si.append(r_si)
                    rate_to_best.append(best_r)
                    if best_v == v_si:
                        best_is_si += 1
                    else:
                        best_not_si += 1
                        if len(mismatch_samples) < 10:
                            mismatch_samples.append(
                                (pi, li, L, si, gsp, sv_sp, v_si, best_v,
                                 round(r_si, 3), round(best_r, 3),
                                 A, vtext_s[v_si][:12], vtext_s[best_v][:12]))
            if ncols % 20000 == 0:
                print("  已扫 %d 列（%.1fs）" % (ncols, time.time() - t2), flush=True)

    # ---------------- 输出 ----------------
    print()
    print("=" * 72)
    print("E-47 R2 段边界错配 ⇒ 底本标点张冠李戴 验证")
    print("=" * 72)
    for k, v in stat.most_common():
        print("  %-26s %8d" % (k, v))
    print()
    print("【对照组：边界相符的列】")
    n = ctrl_best_is_si + ctrl_best_not_si
    print("  可判段 %d" % n)
    print("  grid 段 i 的最佳匹配 == v[si]（配对正确）: %d (%.2f%%)"
          % (ctrl_best_is_si, ctrl_best_is_si / max(n, 1) * 100))
    print("  最佳匹配是别的韵句（配对错误）        : %d (%.2f%%)"
          % (ctrl_best_not_si, ctrl_best_not_si / max(n, 1) * 100))
    if ctrl_rate_to_si:
        arr = np.array(ctrl_rate_to_si)
        print("  A_i vs V_i 对位一致率：中位 %.3f 均值 %.3f  ≥0.9 占比 %.2f%%"
              % (np.median(arr), arr.mean(), (arr >= 0.9).mean() * 100))
    print()
    print("【错配列：段数相等但边界不同】")
    n2 = best_is_si + best_not_si
    print("  可判段 %d" % n2)
    print("  grid 段 i 的最佳匹配 == v[si]（配对正确）: %d (%.2f%%)"
          % (best_is_si, best_is_si / max(n2, 1) * 100))
    print("  最佳匹配是别的韵句（**张冠李戴坐实**）    : %d (%.2f%%)"
          % (best_not_si, best_not_si / max(n2, 1) * 100))
    if rate_to_si:
        a = np.array(rate_to_si)
        b = np.array(rate_to_best)
        print("  A_i vs V_i（错配目标）对位一致率：中位 %.3f 均值 %.3f" % (np.median(a), a.mean()))
        print("  A_i vs 最佳匹配     对位一致率：中位 %.3f 均值 %.3f" % (np.median(b), b.mean()))
        print("  ⇒ 差值 %.3f 点（中位）" % ((np.median(b) - np.median(a)) * 100))
    print()
    if mismatch_samples:
        print("  样本：")
        for s in mismatch_samples:
            print("   p%d l%d L=%d 段%d grid=%s sv=%s" % (s[0], s[1], s[2], s[3], s[4], s[5]))
            print("      声称韵句 v%d 对位一致率 %.3f；实际最佳匹配 v%d 一致率 %.3f"
                  % (s[6], s[8], s[7], s[9]))
            print("      grid段「%s」 | 声称「%s」 | 实际「%s」" % (s[10], s[11], s[12]))
    print()
    print("耗时 %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
