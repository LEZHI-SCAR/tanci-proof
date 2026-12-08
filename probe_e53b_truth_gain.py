# -*- coding: utf-8 -*-
"""E-53b 全书级**收益**度量：`grid` 恒「，」 → `grid_model` 改对了多少、改错了多少。

════════════════════════════════════════════════════════════════════
E-53 验证「改动面」（是否只改了该改的）；本脚本验证「改动**值不值**」。

★ 为什么不用模型推理？
  新审计表里 `grid_model` 段的标点**已经是模型输出**（生产实际采用值），
  旧版标点是**代码常量「，」** ⇒ 两版标点都已知，只需底本真值来裁定对错。
  底本真值来自三个**预计算缓存**（vpunct / row2v / seg_verses）⇒ 秒级完成，
  可与全书重跑并行，不抢 GPU。

★ ★ 关键口径：**只用「边界相符」的段**
  E-47 已证：R2 串列的 grid 切点与韵句边界**64.2% 不符**，
  此时 `vlist[si]`（生产映射）指向的韵句**可能是错的** ⇒ 用它当真值会**高估收益**。
  E-51 又证：内容最佳匹配在短串上噪声极大（F1 侧一致率仅 0.143~0.286）⇒ 也不可靠。
  ⇒ 故本脚本**只统计边界相符（bmatch=True）的段**，边界不符的段单独列出、不计入收益。

★ 判定：
  旧版 = 恒「，」；新版 = 审计表实测值
  改对 = 旧错 & 新对 ；改错 = 旧对 & 新错 ；不变 = 两版同（其中「两版皆错」单列）
"""
import argparse
import collections
import json
import os
import sys

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"

CACHE = os.path.join(BASE, "work", "_v98_verses_cache.npz")
ALIGN_NPZ = os.path.join(BASE, "work", "lhm_align_page", "line_map12mr.npz")
SPLIT_NPZ = os.path.join(BASE, "work", "lhm_align_page", "split_map.npz")
BASE_JSON = os.path.join(BASE, "work", "lhm_teng_base3.json")

import build_lhm_teng3 as PROD
grid_spans = PROD.grid_spans
VERSE_LEN = PROD.VERSE_LEN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit",
                    default=os.path.join(BASE, "work", "teng3_v4_model2_audit.tsv"))
    ap.add_argument("--role", default="grid_model",
                    help="要统计的 role（基线表用 grid，新版用 grid_model）")
    args = ap.parse_args()
    audit_path = args.audit

    print("载入底本韵句缓存 …", flush=True)
    cz = np.load(CACHE, allow_pickle=True)
    vpunct = list(cz["vpunct"])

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

    # 审计表里的 page 是「文件内页号」⇒ 需要 file → 该文件在底稿中的页序
    print("载入底稿页序 …", flush=True)
    d = json.load(open(BASE_JSON, encoding="utf-8"))
    pages = d["pages"]
    by_file = collections.OrderedDict()
    for pi, pg in enumerate(pages):
        by_file.setdefault(pg["f"], []).append(pi)
    print("  底稿 %d 文件" % len(by_file), flush=True)

    print("扫描审计表（只取 grid_model 段）…", flush=True)
    # 统计器：(边界状态) → Counter
    stat = collections.defaultdict(collections.Counter)
    trans = collections.defaultdict(collections.Counter)
    n_no_truth = 0
    n_grid_seg = 0
    n_no_vlist = 0
    n_seg_mismatch = 0
    samples = []

    with open(audit_path, encoding="utf-8", errors="replace") as f:
        f.readline()
        for ln in f:
            q = ln.rstrip("\n").split("\t")
            if len(q) < 9:
                continue
            fname, page, line, col = q[0], int(q[1]), int(q[2]), int(q[3])
            L = int(q[4])
            nseg = int(q[5])
            puncts = q[6].split("|")
            roles = q[7].split("|")
            if args.role not in roles:
                continue
            # ★ 审计表的 page 是**全局页号**（生产端 build_lhm_teng3.py:395
            #   `for pi, pg in pgs`，pi 来自 enumerate(pages)），
            #   与 rowmeta[:,0]（全局页号 1~29994）同口径。
            #   ⚠️ E-48b 用 `enumerate(pgs)` 把全局页号覆盖成文件内页序号 ⇒ 键错配，
            #      本脚本修正为直接用审计表 page。
            pi = page
            li = line
            ci = col
            segs = [(0, L)] if L <= VERSE_LEN else grid_spans(L)
            ri = rowidx.get((pi, li))
            if ri is None:
                n_no_vlist += 1
                continue
            sv = seg_verses.get(ri)
            if not sv or len(sv) != len(segs):
                n_no_vlist += 1
                continue
            bmatch = (segs == [(s, e) for (s, e, _v) in sv])
            vlist = [v for (_s, _e, v) in sv]
            for si, r in enumerate(roles):
                if r != args.role:
                    continue
                n_grid_seg += 1
                if si >= len(puncts) or si >= len(vlist):
                    n_no_truth += 1
                    continue
                v = vlist[si]
                if v < 0 or v >= len(vpunct):
                    n_no_truth += 1
                    continue
                truth = vpunct[v]
                if not truth:
                    n_no_truth += 1
                    continue
                new_p = puncts[si]
                old_p = "，"
                b = "边界相符" if bmatch else "边界不符"
                if old_p == truth and new_p == truth:
                    stat[b]["都不变且都对"] += 1
                elif old_p != truth and new_p == truth:
                    stat[b]["改对"] += 1
                    trans[b][("，", new_p)] += 1
                    if len(samples) < 12:
                        samples.append((fname, page, line, col, si, truth, old_p, new_p))
                elif old_p == truth and new_p != truth:
                    stat[b]["改错"] += 1
                    trans[b][(old_p, new_p)] += 1
                else:
                    stat[b]["都不变且都错"] += 1

    print()
    print("=" * 76)
    print("E-53b 兜底段的「真值可获得性」诊断")
    print("（★ 本脚本**不产出准确率** —— 见下方结论；它的作用是**证伪**"
      "「可以给兜底段算准确率」这一想法）")
    print("=" * 76)
    print("  grid 段总数 %d" % n_grid_seg)
    print("  缺真值（无可用韵句映射）%d" % n_no_truth)
    print("  缺 vlist（无对齐 / 切点数不匹配）%d" % n_no_vlist)
    print()

    for b in ("边界相符", "边界不符"):
        c = stat[b]
        tot = sum(c.values())
        if not tot:
            print("  【%s】无可裁定段" % b)
            continue
        print("  【%s】可裁定 %d 段" % (b, tot))
        print("      改对（，→正确）      %6d  (%.2f%%)"
              % (c["改对"], 100.0 * c["改对"] / tot))
        print("      改错（，→错误）      %6d  (%.2f%%)"
              % (c["改错"], 100.0 * c["改错"] / tot))
        print("      都不变且都对          %6d  (%.2f%%)"
              % (c["都不变且都对"], 100.0 * c["都不变且都对"] / tot))
        print("      都不变且都错          %6d  (%.2f%%)"
              % (c["都不变且都错"], 100.0 * c["都不变且都错"] / tot))
        acc_old = (c["都不变且都对"] + c["改对"]) / tot
        acc_new = (c["都不变且都对"] + c["改错"]) / tot
        print("      ⇒ 旧版(恒「，」)准确率 %.2f%%   新版准确率 %.2f%%   差 %+.2f 点"
              % (100 * acc_old, 100 * acc_new, 100 * (acc_new - acc_old)))
        print("      转换明细：")
        for k, v in trans[b].most_common():
            print("         「%s」→「%s」 %6d" % (k[0], k[1], v))
        print()

    print("  ★★★ 结论（★ 这正是 E-46 在数据层的再验证）：")
    print("     `role=grid` 的列，**生产端本就拿不到 `vlist`**")
    print("     （`row2v=-1`、DP 切分表 `split_map` 不覆盖这些行）")
    print("     ⇒ **兜底段没有底本真值** ⇒ 对它们谈「准确率」是**无源的**。")
    print("     ⇒ 收益度量**只能**走「反事实留出」（借用**别的**有真值的段来模拟），")
    print("        即 `probe_e48b_fallback_cf.py` / `probe_e55_eyeball_check.py`。")
    print()

    print("  ── 样本（改对的段）──")
    for s in samples:
        print("     %s p%s l%s c%s seg%s  真值「%s」 旧「%s」→ 新「%s」" % s)


if __name__ == "__main__":
    main()
