# -*- coding: utf-8 -*-
"""**探针：拆解「拿不到韵句号」的真实构成（E-4i 续）**

════════════════════════════════════════════════════════════════════
★ 上一轮探针（`probe_e20_ri_loss.py`）推翻了一个假设
════════════════════════════════════════════════════════════════════
原假设：「4% 的列在步骤 F 里没有 `ri`」⇒ 落点 = **扩展对齐表覆盖**。

实测发现（`probe_e20`）：
  · **机制 B（列无 ri）只有 10,377 列（1.84%）**，不是 4%；
  · **机制 A（列有 ri 但 `row2v[ri] < 0`，即对齐失败）有 32,739 列（5.81%）**
    —— **这才是主因**；
  · rowmeta 与 base3 **逐行同序**，孤儿键 0、行覆盖缺口 0
    ⇒ **对齐表本身没有"覆盖不到"的行**。

而 `load_rows()` 有三个过滤条件：
  ① 跳过 `pg.get("aux")` 的**附册**页
  ② 只取 `k == 't'`（正文行；`juan`/`banxin` 是卷标/版心标记）
  ③ **汉字数 ≥ 3**（`min_len`）

⇒ 「列无 ri」很可能**不是对齐表的锅**，而是这三个正常过滤条件
   （短行 / 标记行 / 附册）造成的。

════════════════════════════════════════════════════════════════════
本脚本要回答
════════════════════════════════════════════════════════════════════
① 「列无 ri」的 10,377 列，分别是被哪个过滤条件排除的？
② 「有 ri 但 v<0」的 32,739 列，是**哪些行**？
   —— 它们在 1998 底本里**有没有对应内容**？
   —— 是「底本里根本没这一行」还是「有但没匹配上」？
③ 这两类合计对**兜底段数**的实际贡献是多少？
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
BASE3 = os.path.join(BASE, "work", "lhm_teng_base3.json")
SPLIT = os.path.join(ALIGN_DIR, "split_map.npz")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
MIN_LEN = 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()

    d = json.load(open(BASE3, encoding="utf-8"))
    pages = d["pages"]

    # ---------- 重建 base3 的完整单元表（不做过滤）----------
    all_units = {}          # (pi,li) -> (text, k, aux)
    for pi, pg in enumerate(pages):
        aux = bool(pg.get("aux"))
        for li, (t, k) in enumerate(zip(pg["u"], pg["k"])):
            all_units[(pi, li)] = (t, k, aux)
    print("  base3 全部单元：%d" % len(all_units))

    # load_rows 的三道过滤
    from lhm_align_dp import load_rows
    rows = load_rows(pages, min_len=MIN_LEN)
    kept = set()
    for (_h, pi, li) in rows:
        kept.add((pi, li))
    print("  load_rows 保留（行级对齐单位）：%d" % len(kept))

    # 逐条件统计被排除的原因
    reason = collections.Counter()
    aux_units = 0
    k_t = 0
    short = 0
    for (pi, li), (t, k, aux) in all_units.items():
        if aux:
            aux_units += 1
            reason["aux_附册页"] += 1
            continue
        if k != "t":
            reason["k!=t_标记行"] += 1
            continue
        n = len(HAN.findall(t))
        if n < MIN_LEN:
            short += 1
            reason["汉字<3_短行"] += 1
            continue
        reason["保留"] += 1
    print("  单元过滤构成：%s" % dict(reason))

    # ---------- 列级：用审计表核对 ----------
    z = np.load(os.path.join(ALIGN_DIR, "line_map12mr.npz"), allow_pickle=True)
    r2v = z["row2v"]
    rm = z["rowmeta"]
    rowidx = {}
    for ri in range(len(rm)):
        rowidx[(int(rm[ri][0]), int(rm[ri][1]))] = ri

    sz = np.load(SPLIT)
    sv_rows = set(int(x) for x in sz["spl_ri"])

    print()
    print("──── 列级构成拆解 ────")
    if not a.audit or not os.path.exists(a.audit):
        print("  [缺审计表，跳过]")
        return

    c = collections.Counter()
    seg_by_reason = collections.Counter()
    vneg_text = collections.Counter()      # v<0 行的文本长度
    vneg_k = collections.Counter()
    vneg_aux = collections.Counter()
    vneg_in_1998 = 0                        # v<0 行在 1998 底本里能否找到内容
    vneg_samples = []

    with open(a.audit, encoding="utf-8") as f:
        f.readline()
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 9:
                continue
            page, ln, L, nseg, role = (int(p[1]), int(p[2]), int(p[4]),
                                        int(p[5]), p[7])
            c["总列数"] += 1
            ri = rowidx.get((page, ln))
            if ri is None:
                # 为什么没有 ri？
                u = all_units.get((page, ln))
                if u is None:
                    r = "不在base3"
                else:
                    t, k, aux = u
                    if aux:
                        r = "aux_附册页"
                    elif k != "t":
                        r = "k!=t_标记行"
                    elif len(HAN.findall(t)) < MIN_LEN:
                        r = "汉字<3_短行"
                    else:
                        r = "★其它(应无)"
                c["无ri:" + r] += 1
                seg_by_reason[r] += nseg
                continue
            v = int(r2v[ri])
            if v < 0:
                c["有ri_v<0"] += 1
                seg_by_reason["v<0"] += nseg
                u = all_units.get((page, ln))
                if u is not None:
                    t, k, aux = u
                    vneg_text[min(len(HAN.findall(t)), 20)] += 1
                    vneg_k[k] += 1
                    vneg_aux["aux" if aux else "正文"] += 1
                    if len(vneg_samples) < 12:
                        vneg_samples.append((page, ln, len(HAN.findall(t)),
                                             k, "".join(HAN.findall(t))[:30]))
                continue
            # 有 ri 且 v>=0
            if L <= 7:
                c["R1_成功"] += 1
                seg_by_reason["R1_成功"] += nseg
            else:
                if ri in sv_rows:
                    c["R2_有sv"] += 1
                    seg_by_reason["R2_有sv"] += nseg
                else:
                    c["R2_无sv"] += 1
                    seg_by_reason["R2_无sv"] += nseg

    print("  列构成：")
    for k, v in sorted(c.items()):
        print("    %-24s %8d" % (k, v))
    print()
    print("  段贡献（总 %d 段）：" % sum(seg_by_reason.values()))
    tot_seg = sum(seg_by_reason.values())
    for k, v in sorted(seg_by_reason.items(), key=lambda x: -x[1]):
        print("    %-24s %8d  %5.2f%%" % (k, v, 100.0 * v / max(1, tot_seg)))
    print()
    print("  v<0 行的性质：")
    print("    文本长度分布：%s" % dict(sorted(vneg_text.items())))
    print("    k 分布：%s" % dict(vneg_k))
    print("    是否附册页：%s" % dict(vneg_aux))
    if vneg_samples:
        print("    样例：")
        for s in vneg_samples:
            print("      page=%d line=%d len=%d k=%s  %s" % s)

    res = {"n_all_units": len(all_units), "n_kept_rows": len(kept),
           "filter_reason": dict(reason),
           "col": dict(c), "seg_by_reason": dict(seg_by_reason),
           "vneg_len": dict(vneg_text), "vneg_k": dict(vneg_k),
           "vneg_aux": dict(vneg_aux),
           "samples": vneg_samples}
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print("\n-> %s" % a.out)
    print("耗时 %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
