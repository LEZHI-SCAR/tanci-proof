# -*- coding: utf-8 -*-
"""**卷结构先验构建器 v11** —— 把「实测锚点」与「1998 卷结构」合成最终先验。

数据来源（三者互相印证）
------------------------
1. **1998 侧卷结构**（`volmark_pairs.json` 的 3,266 条「第X卷」卷标）
   → 360 卷的**精确起始韵句号** start(vn)。
   实测：卷号 → 起始韵句 **严格递增**（360 卷无一例外），
   且首卷 V2,288 / 末卷 V683,045，卷首间距中位 1,909。
2. **册 ↔ 卷 结构律**：誊印册 k ↔ 1998 卷 (2k-1, 2k)。
   实测 173/180 册成立；与实测锚点比对，中位偏差 **-124** 韵句、MAD 111。
3. **直接实测锚点**（`lhm_anchor_measure.py`）
   174/180 册测出，每册用 5~9 个探针行 + RANSAC 直线共识。

本脚本的产出
------------
`vol_anchor8.json`：每册一行
    r0, r1        誊印行区间
    row, v        锚点（行号 → 韵句号）
    slope         该册实测的「韵句/行」斜率
    pv0, pv1      该册行区间两端对应的**先验韵句号**
    measured      是否实测得出（False = 由结构先验 + 偏差插值补出）
    dev           相对纯结构先验的偏差
    transposed    是否属于**装订错序**的一组

装订错序（本轮新发现）
----------------------
册66 的内容实测落在 1998 卷133~134，册67 的内容落在卷131~132，
而结构律要求 册66↔卷131-132、册67↔卷133-134
⇒ **影印本第六十六冊与第六十七冊的物理顺序是反的**。
这是版本学事实，须记入校记；对齐时按**内容顺序**处理，
并把两册的行块对调，以恢复全局单调。
"""
import config_paths as _cfg
import os
import re
import sys
import json
import bisect
import argparse

import numpy as np

BASE = _cfg.BASE
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")


def load_vol_starts():
    p = os.path.join(OUTDIR, "volmark_pairs.json")
    v98 = json.load(open(p, encoding="utf-8"))["v98"]
    st = {}
    for v, vn, lab in v98:
        st[vn] = min(st.get(vn, v), v)
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor", default=os.path.join(OUTDIR, "vol_anchor7.json"))
    ap.add_argument("--out", default=os.path.join(OUTDIR, "vol_anchor8.json"))
    ap.add_argument("--report", default=os.path.join(BASE, "logs", "lhm_prior_v11_report.json"))
    ap.add_argument("--global-slope", type=float, default=1.1592,
                    help="无实测斜率时的兜底值（实测 174 册中位数）")
    a = ap.parse_args()

    anchors = json.load(open(a.anchor, encoding="utf-8"))
    vstart = load_vol_starts()
    vols_sorted = sorted(vstart.items(), key=lambda x: x[1])
    vnums = [x[0] for x in vols_sorted]
    starts = [x[1] for x in vols_sorted]

    def vstart_of(vn):
        return starts[vnums.index(vn)]

    items = []
    for f, info in anchors.items():
        if "附册" in f:
            continue
        m = re.match(r"^(\d+)_", f)
        items.append((int(m.group(1)), f, info))
    items.sort()

    # ---- 结构先验（纯卷结构，不含实测修正）----
    recs = []
    for num, f, info in items:
        r0, r1 = info["r0"], info["r1"]
        row_a = int(info.get("row", r0))
        a_, b_ = 2 * num - 1, 2 * num + 1
        s_lo = vstart_of(a_) if a_ in vstart else 0
        s_hi = vstart_of(b_) if b_ in vstart else starts[-1] + 1900
        Nr = max(r1 - r0, 1)

        def _struct(r):
            return s_lo + (s_hi - s_lo) * (r - r0) / float(Nr)

        recs.append({
            "num": num, "f": f, "r0": r0, "r1": r1, "row": row_a,
            "struct_v": float(_struct(row_a)),
            "struct_v_at_r0": float(_struct(r0)),
            "struct_v_at_r1": float(_struct(r1)),
            "meas_v": float(info["v"]) if info.get("measured") else None,
            "meas_slope": float(info["meas_slope"]) if info.get("measured") and info.get("meas_slope") else None,
            "meas_sup": info.get("meas_sup"),
            "v_orig": float(info.get("v_orig", info.get("v", 0))),
        })

    # ---- 偏差场 d_k = 实测 - 结构 ----
    for r in recs:
        r["dev"] = (r["meas_v"] - r["struct_v"]) if r["meas_v"] is not None else None

    # ---- 装订错序检测：实测 v 出现倒退 ⇒ 该组册物理顺序反了 ----
    meas = [r for r in recs if r["meas_v"] is not None]
    transposed = set()
    for i in range(1, len(meas)):
        if meas[i]["meas_v"] <= meas[i - 1]["meas_v"]:
            transposed.add(meas[i]["num"])
            transposed.add(meas[i - 1]["num"])

    # ---- 册内倒序检测：读 `diag_lhm_volseq_all.py` 的体检结果 ----
    #   册77 的装帧是「卷154 → 卷153」的反序（实测回落 2,793 韵句），
    #   单调 DP 走不了 ⇒ 对齐时须把该册的行整体反序。
    reversed_vols = set()
    seq_path = os.path.join(BASE, "logs", "lhm_volseq_all.json")
    if os.path.exists(seq_path):
        try:
            sq = json.load(open(seq_path, encoding="utf-8"))
            for k, v in sq.items():
                if v.get("reversal"):
                    reversed_vols.add(int(k))
        except Exception as e:
            print("  ⚠ 装帧体检结果不可用：%r" % (e,))
    print("  册内倒序册：%s" % sorted(reversed_vols))

    # ---- 未实测的册：v = 结构先验 + 偏差插值；斜率 = 邻册实测斜率插值 ----
    meas_idx = [i for i, r in enumerate(recs) if r["meas_v"] is not None]
    for i, r in enumerate(recs):
        if r["meas_v"] is not None:
            r["v"] = r["meas_v"]
            r["slope"] = r["meas_slope"] or a.global_slope
            r["measured"] = True
            r["dev_final"] = float(r["dev"])
            continue
        # 偏差插值
        lo = hi = None
        for j in meas_idx:
            if j < i:
                lo = j
            elif hi is None:
                hi = j
                break
        if lo is not None and hi is not None:
            w = (i - lo) / float(hi - lo)
            dev = recs[lo]["dev"] * (1 - w) + recs[hi]["dev"] * w
            sl = (recs[lo]["slope"] * (1 - w) + recs[hi]["slope"] * w) \
                if "slope" in recs[lo] and "slope" in recs[hi] else a.global_slope
        elif lo is not None:
            dev, sl = recs[lo]["dev"], recs[lo].get("slope", a.global_slope)
        elif hi is not None:
            dev, sl = recs[hi]["dev"], recs[hi].get("slope", a.global_slope)
        else:
            dev, sl = 0.0, a.global_slope
        r["v"] = r["struct_v"] + dev
        r["slope"] = sl
        r["measured"] = False
        r["dev_used"] = float(dev)
        r["dev_final"] = float(dev)

    # ---- 窗口：先验曲线（行 → 韵句）在本册两端的取值 ----
    #   ★ 关键修正（2026-10-30）：**跨度必须用结构卷界，不能用实测斜率外推**。
    #     实测斜率中位 1.159 < 全书密度 1.2384，
    #     用它外推会让 180 册的跨度合计只有 660,031（缺 24,761 = **3.6%**），
    #     误差逐册累积 → 越到书末窗口越窄、尾部被系统性截断。
    #     结构卷界（册 k ↔ 卷 2k-1/2k）的跨度合计 682,657（只缺 2,135 = 0.3%），
    #     因为它用的是 1998 侧的**精确卷界**，没有累积误差。
    #     实测偏差 dev 只用来**平移位置**（修正册首序言/目录带来的偏移），
    #     不改变跨度。
    for r in recs:
        r["pv0"] = r["struct_v_at_r0"] + r["dev_final"]
        r["pv1"] = r["struct_v_at_r1"] + r["dev_final"]
        r["transposed"] = r["num"] in transposed

    # ---- 内容顺序（按 v 排序）vs 物理顺序（按册号）----
    content_order = sorted(range(len(recs)), key=lambda i: recs[i]["v"])

    out = {}
    for r in recs:
        out[r["f"]] = {
            "vol": r["num"], "r0": r["r0"], "r1": r["r1"], "row": r["row"],
            "v": float(round(r["v"])), "v_clean": float(round(r["v"])),
            "v_orig": r["v_orig"], "slope": float(r["slope"]),
            "pv0": float(r["pv0"]), "pv1": float(r["pv1"]),
            "struct_v": r["struct_v"],
            "dev": (r["dev"] if r["dev"] is not None else r.get("dev_used")),
            "measured": r["measured"], "meas_sup": r.get("meas_sup"),
            "transposed": r["transposed"],
            "reversed": r["num"] in reversed_vols,
        }
    # 附册原样
    for f, info in anchors.items():
        if f not in out:
            out[f] = info

    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # ---- 报告 ----
    devs = np.array([r["dev"] for r in recs if r["dev"] is not None])
    span = np.array([r["pv1"] - r["pv0"] for r in recs])
    rowsn = np.array([r["r1"] - r["r0"] for r in recs])
    print("册数 %d；实测 %d，结构补 %d"
          % (len(recs), sum(1 for r in recs if r["measured"]),
             sum(1 for r in recs if not r["measured"])))
    print("偏差（实测-结构）: 中位 %.0f  MAD %.0f" %
          (np.median(devs), np.median(np.abs(devs - np.median(devs))) * 1.4826))
    print("先验跨度/行数: 中位 %.3f  (期望 ≈ 斜率 1.16)" % float(np.median(span / rowsn)))
    print("装订错序册: %s" % sorted(transposed))
    # 内容顺序 vs 物理顺序
    diff = [(recs[content_order[i]]["num"], recs[i]["num"])
            for i in range(len(recs)) if recs[content_order[i]]["num"] != recs[i]["num"]]
    print("内容顺序 != 物理顺序 的位置数: %d  → %s" % (len(diff), diff[:12]))
    json.dump({"n": len(recs),
               "measured": sum(1 for r in recs if r["measured"]),
               "transposed": sorted(transposed),
               "order_mismatch": diff},
              open(a.report, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("-> %s" % a.out)


if __name__ == "__main__":
    main()
