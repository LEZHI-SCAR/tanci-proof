# -*- coding: utf-8 -*-
"""E-46 兜底段（model / grid）根因诊断。

════════════════════════════════════════════════════════════════════
诊断对象
--------
全书 607,053 段里，**底本直取拿不到标点**的有 73,734 段（12.14%）：
  * `model` 56,986 段（9.39%）—— 类型取模型 4 类 argmax
  * `grid`  16,748 段（2.76%）—— 串列内部切点固定兜底「，」

这 73,734 段是**全书标点质量的最后一块短板**，也是唯一尚未启动的
候选工作线（E-4i/E-4h 已否证另两条）。

════════════════════════════════════════════════════════════════════
根因分类（model 段）
--------------------
  A 无对齐行       该列在步骤 F 对齐表里根本没有对应行（ri is None）
  B 韵句未对齐     ri 存在但 row2v < 0（该行没对上任何 1998 韵句）
  C 韵句无标点     ri + v 都有，但该韵句在干净表/行末表里都查不到标点
  D R2 段数不等    串列：sv（步骤 F 实际切点）存在但段数 ≠ grid 段数
                   ⇒ vlist 整体为 None ⇒ **连末段也拿不到底本**
  E R2 无 sv       串列：ri 存在但 split_map 里没有该行的切点记录

════════════════════════════════════════════════════════════════════
★ 重点核查：段边界错配（潜在正确性 bug）
------------------------------------------
生产端对 R2（>7 格）串列的处理是：
    segs  = grid_spans(L)            ← **按 7 格网格切**
    vlist = [v for (_,_,v) in sv]    ← **按 sv 的段序号取韵句**
两者只在 `len(sv) == len(segs)` 时才配对。
⇒ 若 sv 切点与 grid 切点**段数相等但边界不同**
  （例：L=14，grid 切 (0,7)(7,14)，sv 切 (0,6)(6,14)），
  则 sv[0] 的底本标点会被安到 grid 的第 0 段（内容其实不重合）
  ⇒ **底本标点被张冠李戴**（不是"拿不到"，是"拿错了"）。

本探针量化这种错配的规模。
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
BASE_JSON = os.path.join(BASE, "work", "lhm_teng_base3.json")
AUDIT = os.path.join(BASE, "work", "teng3_full_fill_audit.tsv")

# ★★★ 切分函数**直接 import 生产脚本** —— 不另写实现。
#   教训 #23：自写版（曾把 MIN_SEG 写成 3，生产是 4）会造出假结论。
import build_lhm_teng3 as PROD

grid_spans = PROD.grid_spans
split_long_by_grid = PROD.split_long_by_grid
VERSE_LEN = PROD.VERSE_LEN
MIN_SEG = PROD.MIN_SEG

HAN = re.compile(r"[\u4e00-\u9fff]")


def main():
    t0 = time.time()
    print("载入对齐表 …", flush=True)
    z = np.load(ALIGN_NPZ)
    row2v = z["row2v"]
    rowmeta = z["rowmeta"]
    rowidx = {}
    for ri in range(len(rowmeta)):
        rowidx[(int(rowmeta[ri][0]), int(rowmeta[ri][1]))] = ri
    print("  对齐行 %d" % len(rowidx), flush=True)

    print("载入切分表 …", flush=True)
    sz = np.load(SPLIT_NPZ)
    seg_verses = collections.defaultdict(list)
    for k in range(len(sz["spl_ri"])):
        ri = int(sz["spl_ri"][k])
        seg_verses[ri].append((int(sz["spl_off"][k][0]), int(sz["spl_off"][k][1]),
                                int(sz["spl_v"][k])))
    for ri in seg_verses:
        seg_verses[ri].sort()
    print("  有切点记录的行 %d" % len(seg_verses), flush=True)

    print("载入底本韵句 …", flush=True)
    t1 = time.time()
    from lhm_v98_marked import load_v98_verses_marked
    verses = load_v98_verses_marked()
    print("  底本韵句 %d 条（%.1fs）" % (len(verses), time.time() - t1), flush=True)
    verse_punct = {}
    verse_punct_last = {}
    for vv, item in enumerate(verses):
        pf = item[2]
        if not pf:
            continue
        if item[3]:
            verse_punct_last[vv] = pf
        else:
            verse_punct[vv] = pf
    print("  干净表 %d / 行末表 %d" % (len(verse_punct), len(verse_punct_last)),
          flush=True)

    # ---------------- 逐列诊断 ----------------
    cause = collections.Counter()          # model/grid 段根因
    cause_by_role = collections.defaultdict(collections.Counter)

    # 段边界错配检测（R2）
    mismatch_cnt = 0
    mismatch_cols = 0
    mismatch_samples = []
    r2_cols = 0
    r2_sv_ok = 0
    sv_len_equal = 0
    sv_len_diff = 0

    # 兜底段当前标点分布
    fb_punct = collections.Counter()
    fb_punct_by_role = collections.defaultdict(collections.Counter)

    # 段级真值可用性（用于反事实评测的候选池）
    model_has_truth = 0          # model 段中，对应韵句在底本**有**标点（可回查）
    grid_has_truth = 0

    ncols = 0
    t2 = time.time()
    with open(AUDIT, encoding="utf-8", errors="replace") as f:
        f.readline()
        for ln in f:
            q = ln.rstrip("\n").split("\t")
            if len(q) < 9:
                continue
            fname = q[0]
            pi = int(q[1])
            li = int(q[2])
            ci = int(q[3])
            L = int(q[4])
            nseg = int(q[5])
            puncts = q[6].split("|")
            roles = q[7].split("|")
            ncols += 1

            ri = rowidx.get((pi, li))
            vlist = None
            if ri is not None:
                if nseg == 1:
                    v = int(row2v[ri])
                    if v >= 0:
                        vlist = [v]
                else:
                    sv = seg_verses.get(ri)
                    if sv:
                        r2_cols += 1
                        r2_sv_ok += 1
                        if len(sv) == len(puncts):
                            sv_len_equal += 1
                            # ★ 边界是否一致？
                            gsp = grid_spans(L)
                            sv_sp = [(s, e) for (s, e, _v) in sv]
                            if gsp != sv_sp:
                                mismatch_cols += 1
                                mismatch_cnt += len(gsp)
                                if len(mismatch_samples) < 8:
                                    mismatch_samples.append(
                                        (fname, pi, li, L, gsp, sv_sp,
                                         [v for (_s, _e, v) in sv]))
                        else:
                            sv_len_diff += 1
                    if sv and len(sv) == len(puncts):
                        vlist = [v for (_s, _e, v) in sv]

            # ---- 逐段归因 ----
            for si in range(len(roles)):
                role = roles[si]
                if role not in ("model", "grid"):
                    continue
                fb_punct_by_role[role][puncts[si]] += 1
                fb_punct[puncts[si]] += 1

                # 根因
                if ri is None:
                    c = "A_无对齐行"
                elif nseg == 1:
                    v = int(row2v[ri])
                    if v < 0:
                        c = "B_韵句未对齐"
                    else:
                        # 有 v，查底本标点
                        if v in verse_punct or v in verse_punct_last:
                            c = "C2_有标点却没取到"
                        else:
                            c = "C_韵句无标点"
                else:
                    sv = seg_verses.get(ri)
                    if not sv:
                        c = "E_R2无sv"
                    elif len(sv) != len(puncts):
                        c = "D_R2段数不等"
                    else:
                        v = sv[si][2]
                        if v in verse_punct or v in verse_punct_last:
                            c = "C2_有标点却没取到"
                        else:
                            c = "C_韵句无标点"

                # 额外：model 段若其韵句在底本有标点（说明是映射问题，可回查）
                if role == "model":
                    vv = None
                    if vlist is not None and si < len(vlist):
                        vv = vlist[si]
                    if vv is not None and (vv in verse_punct or vv in verse_punct_last):
                        model_has_truth += 1
                elif role == "grid":
                    vv = None
                    if vlist is not None and si < len(vlist):
                        vv = vlist[si]
                    if vv is not None and (vv in verse_punct or vv in verse_punct_last):
                        grid_has_truth += 1

                cause[c] += 1
                cause_by_role[role][c] += 1

            if ncols % 100000 == 0:
                print("  已扫 %d 列（%.1fs）" % (ncols, time.time() - t2), flush=True)

    # ---------------- 输出 ----------------
    tot_fb = sum(cause.values())
    print()
    print("=" * 72)
    print("E-46 兜底段根因诊断")
    print("=" * 72)
    print("列数 %d | 兜底段 %d" % (ncols, tot_fb))
    print()
    print("【根因分布】")
    for c, n in cause.most_common():
        print("  %-22s %8d  (%5.2f%%)" % (c, n, n / max(tot_fb, 1) * 100))
    print()
    print("【按角色拆】")
    for role in ("model", "grid"):
        cc = cause_by_role[role]
        t = sum(cc.values())
        print("  %s（%d 段）:" % (role, t))
        for c, n in cc.most_common():
            print("     %-22s %8d  (%5.2f%%)" % (c, n, n / max(t, 1) * 100))
    print()
    print("【兜底段当前标点分布】")
    for role in ("model", "grid"):
        cc = fb_punct_by_role[role]
        t = sum(cc.values())
        print("  %s（%d 段）:" % (role, t))
        for p, n in cc.most_common():
            print("     「%s」 %8d  (%5.2f%%)" % (p, n, n / max(t, 1) * 100))
    print()
    print("【R2 串列段边界错配检测】")
    print("  R2 列（有 sv 记录） %d" % r2_cols)
    print("  sv 段数 == grid 段数 %d | 不等 %d" % (sv_len_equal, sv_len_diff))
    print("  ★ 段数相等但**边界不同**的列：%d 列，涉及 %d 段"
          % (mismatch_cols, mismatch_cnt))
    if mismatch_cols:
        print("  ⇒ 这些列的底本标点按段序号配对，边界不符 ⇒ **张冠李戴**")
        for s in mismatch_samples:
            print("     %s p%d l%d L=%d grid=%s sv=%s v=%s"
                  % (s[0][:14], s[1], s[2], s[3], s[4], s[5], s[6]))
    print()
    print("【反事实评测候选池】")
    print("  model 段中「韵句在底本其实有标点」: %d" % model_has_truth)
    print("  grid  段中「韵句在底本其实有标点」: %d" % grid_has_truth)
    print("  （>0 说明存在**映射错配**，是可直接回收的确定性收益）")
    print()
    print("耗时 %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
