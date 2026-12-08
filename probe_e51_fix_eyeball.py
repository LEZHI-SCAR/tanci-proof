# -*- coding: utf-8 -*-
"""E-51 边界错配修复的**独立验证**：人工可判读的对照样本。

════════════════════════════════════════════════════════════════════
为什么必须做这一步
------------------
E-50 报告「F1 恒用内容最佳匹配」比现状 F0 高 +3.84 点，
但那个数字**部分循环论证**：
  * 真值 = ±8 窗口 + 长度惩罚 的内容匹配
  * F1   = ±3 窗口 的内容匹配
  ⇒ 两者方法同源 ⇒ F1 被"美化"。

★ 真正该问的问题不是「F1 离真值多远」，
  而是 **「在 F0 与 F1 给出不同标点的那些段上，哪个标点让整句读起来是对的？」**
  ⇒ 这必须由**读句判断**，不能由任何自动指标回答。

本探针做什么
------------
只导出 **F0 与 F1 分歧**的段（真正需要判读的少数），
每条给出：完整列文本 + 两种标点方案下的**整句效果**，
供人工逐条判断。

★ 只导出分歧段（不导出全部），因为只有分歧处才需要判读。
★ 每条都打印**底本原文**（韵句文本 + 其标点），便于对照。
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


def main():
    t0 = time.time()
    z = np.load(ALIGN_NPZ)
    rowmeta = z["rowmeta"]
    rowidx = {}
    for ri in range(len(rowmeta)):
        rowidx((int(rowmeta[ri][0]), int(rowmeta[ri][1]))) if False else None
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

    cz = np.load(CACHE, allow_pickle=True)
    vtext_s = list(cz["vtext_s"])
    vtext = list(cz["vtext"])
    vpunct = list(cz["vpunct"])

    from opencc import OpenCC
    cc = OpenCC("t2s")

    out = []
    n_diff = 0
    ncols = 0
    t2 = time.time()
    with open(AUDIT, encoding="utf-8", errors="replace") as f:
        f.readline()
        for ln in f:
            q = ln.rstrip("\n").split("\t")
            if len(q) < 9:
                continue
            fname = q[0]; pi = int(q[1]); li = int(q[2])
            L = int(q[4]); nseg = int(q[5])
            roles = q[7].split("|"); puncts = q[6].split("|"); text = q[8]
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
            if gsp == [(s, e) for (s, e, _v) in sv]:
                continue                      # 只看边界不符的列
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

            # 该列两种方案下的完整句子
            seg_txt = ["".join(han[s0:s1]) for (s0, s1) in gsp]
            f0_pts = list(puncts)
            f1_pts = list(puncts)
            changed = False
            detail = []
            for si, (s0, s1) in enumerate(gsp):
                if si >= len(vlist) or si >= len(roles):
                    break
                if roles[si] not in ("bottom", "bottom_last"):
                    continue
                A = cc.convert("".join(han[s0:s1]))
                if not A:
                    continue
                v_si = vlist[si]
                p_f0 = puncts[si]
                if not p_f0 or not (0 <= v_si < len(vpunct)):
                    continue
                b1 = None; b1r = -1.0
                for vv in cand:
                    r = pos_rate(A, vtext_s[vv])
                    if r > b1r:
                        b1r = r; b1 = vv
                if b1 is None or b1r <= 0 or not (0 <= b1 < len(vpunct)):
                    continue
                p_f1 = vpunct[b1]
                if p_f1 != p_f0:
                    changed = True
                    f1_pts[si] = p_f1
                    detail.append((si, seg_txt[si], p_f0, v_si, p_f1, b1,
                                   round(b1r, 3),
                                   vtext[v_si] if 0 <= v_si < len(vtext) else "",
                                   vtext[b1] if 0 <= b1 < len(vtext) else ""))
            if not changed:
                continue
            n_diff += 1
            if len(out) < 40:
                out.append((fname, pi, li, L, gsp, sv,
                            seg_txt, f0_pts, f1_pts, detail))
            if ncols % 20000 == 0:
                print("  已扫 %d 列（%.1fs）" % (ncols, time.time() - t2), flush=True)

    print()
    print("=" * 72)
    print("E-51 F0 vs F1 分歧样本（供人工判读）")
    print("=" * 72)
    print("边界不符且 F0/F1 标点不同的列：%d 列" % n_diff)
    print()
    for i, (fname, pi, li, L, gsp, sv, seg_txt, f0_pts, f1_pts, detail) in enumerate(out):
        print("─" * 70)
        print("[%d] %s p%d l%d  L=%d" % (i + 1, fname[:16], pi, li, L))
        print("    grid切点 %s | sv切点 %s" % (gsp, [(s, e) for (s, e, _v) in sv]))
        print("    现状F0 整句： %s" % "".join(t + p for t, p in zip(seg_txt, f0_pts)))
        print("    修复F1 整句： %s" % "".join(t + p for t, p in zip(seg_txt, f1_pts)))
        for (si, stxt, p0, v0, p1, v1, r, t0, t1) in detail:
            print("      段%d「%s」" % (si, stxt))
            print("        F0: v%-6d 「%s」%s" % (v0, t0, p0))
            print("        F1: v%-6d 「%s」%s   (对位一致率 %.3f)"
                  % (v1, t1, p1, r))
    print()
    print("耗时 %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
