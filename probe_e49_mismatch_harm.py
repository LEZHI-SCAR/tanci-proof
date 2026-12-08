# -*- coding: utf-8 -*-
"""E-49 R2 边界错配 ⇒ **实际标点损害**的量化。

════════════════════════════════════════════════════════════════════
E-47 已证实的 bug
-----------------
生产端 R2（>7 格串列）：
    segs  = grid_spans(L)            ← 按 7 格网格切段
    vlist = [v for (_,_,v) in sv]    ← 按**段序号**取步骤 F 的韵句号
配对条件只比**段数**（`len(sv) == len(segs)`），**不比边界**。

⇒ 16,481 列「段数相等但边界不同」（占 R2 列 64.2%），
   其 grid 段 i 被赋予了 sv 段 i 对应的韵句号 ⇒ 段与韵句**实际不对应**。

E-47 的内容验证：错配列中「grid 段 i 的最佳匹配 ≠ v[si]」占 **10.92%**。

════════════════════════════════════════════════════════════════════
★ 本探针回答的关键问题（本工程线此前未回答）
──────────────────────────────────────────────
「张冠李戴」≠「标点错」。

生产端取的是 `verse_punct[v[si]]`（该韵句在底本的标点）。
而真正该取的是 `verse_punct[v_best]`（内容最佳匹配韵句的标点）。

⇒ 若 `punct(v[si]) == punct(v_best)` ⇒ **虽然韵句错配，标点却恰好正确**
   ⇒ **无实际损害**（只是"取错了源但答案对"）。
⇒ 若两者不同 ⇒ **真实的标点错误**，且是**已交付产物里的错误**。

本探针直接量化：
  ① 错配列中，标点实际错误的段数与占比
  ② 折算到全书 R2 段规模的**绝对错误量**
  ③ 若改用「内容最佳匹配」重取标点，能回收多少

★ 口径要求：
  - 切分函数直接 import 生产脚本（教训 #23）
  - 字形两侧统一 opencc t2s 再比
  - 匹配度量用**对位一致率**（教训 #56：LCS 会造出 44% 假平手）
  - 只在**韵句在底本有标点**时才有可比性（无标点 ⇒ 无害也无益）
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
    """**对位一致率**：逐格比，不许跳格。分母 min(len)。"""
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
    cz = np.load(CACHE, allow_pickle=True)
    vtext_s = list(cz["vtext_s"])
    vpunct = list(cz["vpunct"])
    vlast = list(cz["vlast"])
    print("  韵句 %d 条" % len(vtext_s), flush=True)

    from opencc import OpenCC
    cc = OpenCC("t2s")

    # ---------------- 扫描 ----------------
    # 统计口径（只针对 role ∈ {bottom, bottom_last} 的段，
    #             因为只有这些段生产端真的「取了底本标点」）：
    #   n_cmp          可比段数（v[si] 与 v_best 都有底本标点）
    #   n_mismatch_v   韵句错配（best != v[si]）
    #   n_punct_diff   标点实际不同（真错误）
    #   n_punct_same   韵句错配但标点恰好一致（无实际损害）
    stat = collections.Counter()
    by_bound = collections.defaultdict(collections.Counter)
    samples = []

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
            sv_sp = [(s, e) for (s, e, _v) in sv]
            same_boundary = (gsp == sv_sp)
            bname = "边界相符" if same_boundary else "边界不符"
            stat["R2_列_段数等"] += 1
            stat[bname + "_列"] += 1

            han = HAN.findall(text)
            if len(han) != L:
                continue
            vlist = [v for (_s, _e, v) in sv]
            cand = set()
            for v in vlist:
                for dv in range(-3, 4):
                    vv = v + dv
                    if 0 <= vv < len(vtext_s) and vtext_s[vv]:
                        cand.add(vv)
            cand = sorted(cand)

            for si, (s0, s1) in enumerate(gsp):
                if si >= len(vlist):
                    break
                if si >= len(roles):
                    break
                role = roles[si]
                if role not in ("bottom", "bottom_last"):
                    continue
                A = cc.convert("".join(han[s0:s1]))
                if not A:
                    continue
                v_si = vlist[si]
                if not (0 <= v_si < len(vpunct)):
                    continue
                p_si = vpunct[v_si]
                if not p_si:
                    continue        # 生产端在干净表/行末表都没查到 ⇒ 走兜底，不属本探针
                best_v = None
                best_r = -1.0
                for vv in cand:
                    r = pos_rate(A, vtext_s[vv])
                    if r > best_r:
                        best_r = r
                        best_v = vv
                if best_v is None or best_r <= 0:
                    continue
                p_best = vpunct[best_v] if 0 <= best_v < len(vpunct) else ""
                if not p_best:
                    continue        # 最佳匹配韵句无底本标点 ⇒ 无可比真值

                stat[bname + "_段"] += 1
                by_bound[bname]["段"] += 1
                if best_v != v_si:
                    stat[bname + "_段_韵句错配"] += 1
                    by_bound[bname]["韵句错配"] += 1
                    if p_si != p_best:
                        stat[bname + "_段_标点真错"] += 1
                        by_bound[bname]["标点真错"] += 1
                        if len(samples) < 12:
                            samples.append((pi, li, L, si, gsp, sv_sp, v_si,
                                            best_v, p_si, p_best,
                                            A, vtext_s[v_si][:12],
                                            vtext_s[best_v][:12]))
                    else:
                        stat[bname + "_段_标点恰好一致"] += 1
                        by_bound[bname]["标点恰好一致"] += 1
                else:
                    stat[bname + "_段_韵句正确"] += 1
                    by_bound[bname]["韵句正确"] += 1
            if ncols % 20000 == 0:
                print("  已扫 %d 列（%.1fs）" % (ncols, time.time() - t2), flush=True)

    # ---------------- 输出 ----------------
    print()
    print("=" * 72)
    print("E-49 R2 边界错配 ⇒ 实际标点损害量化")
    print("=" * 72)
    for k in sorted(stat):
        print("  %-28s %8d" % (k, stat[k]))
    print()
    print("【核心结论：错配 ≠ 错标点】")
    for bname in ("边界相符", "边界不符"):
        cc2 = by_bound[bname]
        seg = cc2["段"]
        if not seg:
            continue
        mis = cc2["韵句错配"]
        real = cc2["标点真错"]
        same = cc2["标点恰好一致"]
        print("  ── %s ──" % bname)
        print("     可比段 %d | 韵句错配 %d (%.2f%%) | 其中标点真错 %d (%.2f%%)"
              % (seg, mis, mis / seg * 100, real, real / seg * 100))
        if mis:
            print("     ⇒ 错配段中 %.2f%% 的标点**恰好一致**（无实际损害）"
                  % (same / mis * 100))
    print()
    # 折算
    mis_rate = {}
    for bname in ("边界相符", "边界不符"):
        cc2 = by_bound[bname]
        if cc2["段"]:
            mis_rate[bname] = cc2["标点真错"] / cc2["段"]
    if "边界不符" in mis_rate:
        # 全书错配列的段数（E-46 实测 36,079）
        n_mismatch_seg = 36079
        est = n_mismatch_seg * mis_rate["边界不符"]
        print("【折算到全书】")
        print("  E-46 实测全书错配列涉及 %d 段" % n_mismatch_seg)
        print("  按本次实测的错配列标点真错率 %.4f%% ⇒ 折算 **%.0f 段真实标点错误**"
              % (mis_rate["边界不符"] * 100, est))
        print("  占全书 607,053 段的 %.3f%%" % (est / 607053 * 100))
        if "边界相符" in mis_rate:
            print("  （对照：边界相符列的同口径真错率 %.4f%% ⇒ %.0f 段）"
                  % (mis_rate["边界相符"] * 100, 36865 * mis_rate["边界相符"]))
    print()
    if samples:
        print("【标点真错样本】")
        for s in samples:
            print("   p%d l%d L=%d 段%d grid=%s sv=%s" % (s[0], s[1], s[2], s[3], s[4], s[5]))
            print("      生产取 v%d「%s」 | 内容最佳 v%d「%s」"
                  % (s[6], s[8], s[7], s[9]))
            print("      grid段「%s」 | 声称「%s」 | 实际「%s」" % (s[10], s[11], s[12]))
    print()
    print("耗时 %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
