# -*- coding: utf-8 -*-
"""E-53d 核查：E-48b 反事实评测的**页号口径**是否错配（影响其真值可信度）。

════════════════════════════════════════════════════════════════════
疑点：
  · 生产端 `build_lhm_teng3.py:395`  `for pi, pg in pgs`
    ⇒ 审计表 `page` 字段 = **全局页号**（rowmeta[:,0] 亦为全局页号 1~29994）
  · E-48b `probe_e48b_fallback_cf.py:257`  `for pi, pg in enumerate(pgs)`
    ⇒ `enumerate` 把 pi 覆盖成 **文件内页序号**
  · 而 E-48b 查询时用 `pi = int(q[1])` = **全局页号** 去查 colmap
    ⇒ ★ **系统性偏移一整页** ⇒ vlist / 真值可能指向**别的页**的韵句

★ 本脚本用「内容对位一致率」当探针（与生产映射无关）：
  对每个 grid 列，取该列文字 A，分别在两种口径下算 vlist 候选韵句的
  **对位一致率**（教训 #56：逐格比，不用 LCS）。
  ⇒ 口径正确的那一种，对位一致率应显著更高。

  口径 A（E-48b 现状）：colmap 键 = 文件内页序号，查询 = 全局页号
  口径 B（应为正确）  ：colmap 键 = 全局页号，      查询 = 全局页号

★ 不跑模型、不改任何生产文件，只做诊断。
"""
import collections
import json
import os
import sys

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
import build_lhm_teng3 as PROD
grid_spans = PROD.grid_spans
VERSE_LEN = PROD.VERSE_LEN
HAN = PROD.HAN

CACHE = os.path.join(BASE, "work", "_v98_verses_cache.npz")
ALIGN_NPZ = os.path.join(BASE, "work", "lhm_align_page", "line_map12mr.npz")
SPLIT_NPZ = os.path.join(BASE, "work", "lhm_align_page", "split_map.npz")
BASE_JSON = os.path.join(BASE, "work", "lhm_teng_base3.json")
AUDIT = os.path.join(BASE, "work", "teng3_full_audit2.tsv")


def pos_rate(a, b):
    """对位一致率（教训 #56）：逐格比，不许跳格。"""
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    return sum(1 for i in range(n) if a[i] == b[i]) / n


def main():
    cz = np.load(CACHE, allow_pickle=True)
    vpunct = list(cz["vpunct"])
    vtext_s = list(cz["vtext_s"])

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

    d = json.load(open(BASE_JSON, encoding="utf-8"))
    pages = d["pages"]
    by_file = collections.OrderedDict()
    for pi, pg in enumerate(pages):
        by_file.setdefault(pg["f"], []).append((pi, pg))

    NFILE = int(os.environ.get("E53D_FILES", "8"))
    all_files = list(by_file.keys())
    step = len(all_files) / float(min(NFILE, len(all_files)))
    pick = [all_files[int(i * step)] for i in range(min(NFILE, len(all_files)))]
    want = set(pick)

    rows = collections.defaultdict(list)
    with open(AUDIT, encoding="utf-8", errors="replace") as f:
        f.readline()
        for ln in f:
            q = ln.rstrip("\n").split("\t")
            if len(q) < 9:
                continue
            if q[0] in want:
                rows[q[0]].append(q)
    print("抽样文件 %d 个，审计列 %d" % (len(pick), sum(len(v) for v in rows.values())))

    # 两种口径各建一份 colmap
    # 键 = (fname, 页号, li, ci)；ci = **文件内所有列的序号**（含对白列，与审计表 col 同口径）
    cmA = {}     # E-48b 现状：键 = (文件内页序号, li, ci)
    cmB = {}     # 正确：键 = (全局页号, li, ci)
    for fname in pick:
        pgs = by_file[fname]
        ci = -1
        for local_pi, (gpi, pg) in enumerate(pgs):
            for li, (t, k) in enumerate(zip(pg["u"], pg["k"])):
                ci += 1
                if k not in ("text", "t"):
                    continue
                han = HAN.findall(t)
                L = len(han)
                segs = [(0, L)] if L <= VERSE_LEN else grid_spans(L)
                for key_pi, tgt in ((local_pi, cmA), (gpi, cmB)):
                    ri = rowidx.get((key_pi, li))
                    if ri is None:
                        continue
                    if len(segs) == 1:
                        v = int(row2v[ri])
                        vlist = [v] if v >= 0 else None
                        bmatch = True
                    else:
                        sv = seg_verses.get(ri)
                        if sv and len(sv) == len(segs):
                            vlist = [v for (_s, _e, v) in sv]
                            bmatch = (segs == [(s, e) for (s, e, _v) in sv])
                        else:
                            vlist = None
                            bmatch = False
                    tgt[(fname, key_pi, li, ci)] = (vlist, bmatch, segs)

    # 逐列比对两种口径
    stat = collections.Counter()
    rates = {"A": [], "B": []}
    n_both = 0
    samples = []
    for fname in pick:
        for q in rows[fname]:
            gpi = int(q[1]); li = int(q[2]); ci = int(q[3])
            L = int(q[4]); nseg = int(q[5])
            roles = q[7].split("|")
            text = q[8]
            han = HAN.findall(text)
            if len(han) != L:
                continue
            segs = [(0, L)] if L <= VERSE_LEN else grid_spans(L)
            res = {}
            for tag, cm, key_pi in (("A", cmA, gpi), ("B", cmB, gpi)):
                vinfo = cm.get((fname, key_pi, li, ci))
                if vinfo is None:
                    res[tag] = None
                    continue
                vlist, bmatch, _sg = vinfo
                if not vlist or len(vlist) != len(segs):
                    res[tag] = None
                    continue
                # 取该列第 0 段文字，取 vlist 里各韵句的最好对位一致率
                best = 0.0
                for v in vlist:
                    if 0 <= v < len(vtext_s) and vtext_s[v]:
                        best = max(best, pos_rate(han[:segs[0][1] + 1], vtext_s[v]))
                res[tag] = best
            if res["A"] is None and res["B"] is None:
                stat["两口径都无 vlist"] += 1
                continue
            n_both += 1
            ra = res["A"] if res["A"] is not None else 0.0
            rb = res["B"] if res["B"] is not None else 0.0
            rates["A"].append(ra)
            rates["B"].append(rb)
            if rb > ra + 0.15:
                stat["B 明显更高"] += 1
            elif ra > rb + 0.15:
                stat["A 明显更高"] += 1
            else:
                stat["两者相当"] += 1
            if len(samples) < 8 and rb > ra + 0.15:
                samples.append((fname[:14], gpi, li, ci, round(ra, 3), round(rb, 3)))

    print()
    print("=" * 74)
    print("E-53d 页号口径核查（探针 = 段文字与韵句的**对位一致率**）")
    print("=" * 74)
    print("  口径 A（E-48b 现状：键=文件内页序号，查询=全局页号）")
    print("  口径 B（正确    ：键=全局页号，      查询=全局页号）")
    print()
    for k, v in stat.most_common():
        print("  %-16s %6d" % (k, v))
    if rates["A"]:
        print()
        print("  口径 A 对位一致率 中位 %.4f   均值 %.4f"
              % (np.median(rates["A"]), float(np.mean(rates["A"]))))
        print("  口径 B 对位一致率 中位 %.4f   均值 %.4f"
              % (np.median(rates["B"]), float(np.mean(rates["B"]))))
        print("  ⇒ %s" % ("★ 口径 B 显著更优 ⇒ E-48b 存在页号错配"
                          if np.median(rates["B"]) > np.median(rates["A"]) + 0.05
                          else "口径差异不显著"))
    print()
    print("  ── B 明显更优的样本 ──")
    for s in samples:
        print("     %s gpi=%d li=%d ci=%d   A=%.3f  B=%.3f" % s)


if __name__ == "__main__":
    main()
