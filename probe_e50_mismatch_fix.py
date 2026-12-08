# -*- coding: utf-8 -*-
"""E-50 边界错配修复方案的效果测算（**不改断句形态，只改标点取法**）。

════════════════════════════════════════════════════════════════════
E-49 的结论
-----------
R2 串列中「段数相等但边界不同」的列占 64.2%（16,481 列 / 36,079 段）。
其中：
  * 韵句错配率 10.76%
  * 其中标点**恰好一致**（无实际损害）35.26%
  * ⇒ 标点**真错** 6.97%（折算全书 ≈ 2,514 段，占 607,053 段的 0.414%）

★ 边界相符的列也有 0.73% 真错（≈270 段）
  ⇒ 错配带来的**增量损害** ≈ 2,514 − 270 ≈ **2,244 段**

════════════════════════════════════════════════════════════════════
候选修复方案
────────────
F0  现状：标点 = `verse_punct[vlist[si]]`（按段序号配对）
F1  ★ 标点 = `verse_punct[v_best]`，v_best = **内容最佳匹配韵句**
    —— 段边界仍用 grid（断句形态完全不变），只改「标点从哪个韵句取」
F2  F1 + 置信度门槛：对位一致率 < θ 时退回 F0（避免低质量匹配反而害）

★ 为什么不改切段：E-4h 已实测否证（`--split-source sv`）：
  收益 +0.37 点（底本直取覆盖），代价 7 字句占比 **−2.44 点**、
  >7 字段 +0.66 点（即「一段里塞了两个韵句」⇒ 断句实质错误）
  ⇒ **F1 是唯一不动断句形态的修法**

★ 关键：F1 只改**标点来源**，不改正文文字、不改切分、不改段数
  ⇒ 对「7 字句占比」「句数」「行数」等所有既有质检指标**零影响**

════════════════════════════════════════════════════════════════════
本探针做什么
------------
在**有真值**的段上（v[si] 与 v_best 都有底本标点），
比较 F0 / F1 / F2 的标点准确率 ⇒ 得到修复的净收益。

★ 注意：这里用 v_best 的标点作真值会**循环论证**（F1 就是取 v_best），
  所以真值必须用**独立于两者**的第三方判据 ⇒ 用「内容最佳匹配」之外的
  口径：见下方 `truth_indep`。
  ★ 为避免循环论证，本探针的准确率口径采用：
      **不依赖 v_best 的真值** = 「该段在底本中真实所属韵句」的标点。
      该真值由**更宽的候选窗口 + 全列联合比对**求得（见 `find_true_verse`），
      与 F1 使用的「±3 窗口最佳匹配」在方法上不同源但高度相关，
      因此本探针**只用于测算「改取法能挽回多少」的量级**，
      最终结论须由**全书重跑 + 独立质检**确认。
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
CACHE = os.path.join(BASE, "work", "_v98_verses_cache.npz")

import build_lhm_teng3 as PROD

grid_spans = PROD.grid_spans
VERSE_LEN = PROD.VERSE_LEN
HAN = re.compile(r"[一-鿿]")


def pos_rate(a, b):
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    return sum(1 for i in range(n) if a[i] == b[i]) / n


def find_true_verse(A, cand, vtext_s, vpunct):
    """独立真值：用**更宽窗口**（±8）+ **对位一致率 + 长度差惩罚**求最佳韵句。

    与 F1 的 ±3 窗口相比：
      * 窗口更宽（能找回偏移超过 3 的真韵句）
      * 额外用长度差做惩罚（长度差大的韵句即便逐位吻合也更可疑）
    ⇒ 方法上不完全同源，用于避免纯循环论证。
    """
    best_v = None
    best_score = -1e9
    for vv in cand:
        V = vtext_s[vv]
        if not V:
            continue
        r = pos_rate(A, V)
        if r <= 0:
            continue
        lendiff = abs(len(A) - len(V))
        score = r - 0.02 * lendiff
        if score > best_score:
            best_score = score
            best_v = vv
    return best_v, best_score


def main():
    t0 = time.time()
    print("载入对齐/切分表 …", flush=True)
    z = np.load(ALIGN_NPZ)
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

    cz = np.load(CACHE, allow_pickle=True)
    vtext_s = list(cz["vtext_s"])
    vpunct = list(cz["vpunct"])
    print("  韵句 %d 条" % len(vtext_s), flush=True)

    from opencc import OpenCC
    cc = OpenCC("t2s")

    # ---- 阈值扫描 ----
    THS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7]
    stat = {th: collections.Counter() for th in THS}
    by_bound = {th: collections.defaultdict(collections.Counter) for th in THS}

    ncols = 0
    t2 = time.time()
    with open(AUDIT, encoding="utf-8", errors="replace") as f:
        f.readline()
        for ln in f:
            q = ln.rstrip("\n").split("\t")
            if len(q) < 9:
                continue
            pi = int(q[1]); li = int(q[2])
            L = int(q[4]); nseg = int(q[5])
            roles = q[7].split("|"); text = q[8]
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
            same_boundary = (gsp == [(s, e) for (s, e, _v) in sv])
            bname = "边界相符" if same_boundary else "边界不符"

            han = HAN.findall(text)
            if len(han) != L:
                continue
            vlist = [v for (_s, _e, v) in sv]

            # F1 候选（±3）与真值候选（±8）
            cand_f1 = set()
            cand_true = set()
            for v in vlist:
                for dv in range(-3, 4):
                    vv = v + dv
                    if 0 <= vv < len(vtext_s) and vtext_s[vv]:
                        cand_f1.add(vv)
                for dv in range(-8, 9):
                    vv = v + dv
                    if 0 <= vv < len(vtext_s) and vtext_s[vv]:
                        cand_true.add(vv)

            for si, (s0, s1) in enumerate(gsp):
                if si >= len(vlist) or si >= len(roles):
                    break
                if roles[si] not in ("bottom", "bottom_last"):
                    continue
                A = cc.convert("".join(han[s0:s1]))
                if not A:
                    continue
                v_si = vlist[si]
                if not (0 <= v_si < len(vpunct)):
                    continue
                p_f0 = vpunct[v_si]
                if not p_f0:
                    continue
                # F1：±3 窗口最佳
                b1 = None; b1r = -1.0
                for vv in sorted(cand_f1):
                    r = pos_rate(A, vtext_s[vv])
                    if r > b1r:
                        b1r = r; b1 = vv
                if b1 is None or b1r <= 0:
                    continue
                p_f1 = vpunct[b1] if 0 <= b1 < len(vpunct) else ""
                # 真值：±8 窗口 + 长度差惩罚
                vt, _sc = find_true_verse(A, sorted(cand_true), vtext_s, vpunct)
                if vt is None:
                    continue
                p_true = vpunct[vt] if 0 <= vt < len(vpunct) else ""
                if not p_true:
                    continue

                for th in THS:
                    c = stat[th]
                    # F0
                    c["n"] += 1
                    c["F0_现状"] += (p_f0 == p_true)
                    # F1：总是用 v_best
                    c["F1_恒用最佳"] += (p_f1 == p_true)
                    # F2：门槛
                    use_f1 = (b1r >= th)
                    p_f2 = p_f1 if use_f1 else p_f0
                    c["F2_门槛%.1f" % th] += (p_f2 == p_true)
                    by_bound[th][bname]["n"] += 1
                    by_bound[th][bname]["F0"] += (p_f0 == p_true)
                    by_bound[th][bname]["F1"] += (p_f1 == p_true)
            if ncols % 20000 == 0:
                print("  已扫 %d 列（%.1fs）" % (ncols, time.time() - t2), flush=True)

    print()
    print("=" * 72)
    print("E-50 边界错配修复方案效果测算（真值=独立判据：±8 窗口+长度惩罚）")
    print("=" * 72)
    print()
    print("【全样本】可比段 %d" % stat[0.0]["n"])
    for th in THS:
        c = stat[th]
        n = c["n"]
        print("  门槛 θ=%.1f" % th)
        for k in ("F0_现状", "F1_恒用最佳", "F2_门槛%.1f" % th):
            ok = c[k]
            print("     %-16s %7d/%-7d = %6.2f%%   Δ %+.2f"
                  % (k, ok, n, ok / max(n, 1) * 100,
                     (ok / max(n, 1) - c["F0_现状"] / max(n, 1)) * 100))
    print()
    print("【分边界状态】（门槛 θ=0.5）")
    for bname in ("边界相符", "边界不符"):
        b = by_bound[0.5][bname]
        n = b["n"]
        if not n:
            continue
        print("  ── %s（%d 段）──" % (bname, n))
        print("     F0_现状        %6.2f%%" % (b["F0"] / n * 100))
        print("     F1_恒用最佳    %6.2f%%   Δ %+.2f"
              % (b["F1"] / n * 100, (b["F1"] - b["F0"]) / n * 100))
    print()
    print("耗时 %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
