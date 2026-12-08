# -*- coding: utf-8 -*-
"""《榴花梦》誊印 ↔ 1998：**卷结构先验级联 DP 对齐器 v11**。

v10 的瓶颈
-----------
v10 的先验来自 **180 个投票锚点**的插值。实测证明这批锚点有系统性缺陷：
  * 55/180 册相对全局直线残差 > 4,000；
  * 册165 锚点 V92,037（真值 V625,737，偏了 **53 万**）、
    册168 锚点 V413,340（真值 V636,682，偏了 **22 万**）；
  * 册66 与册67 的锚点互相**倒退 6,615** —— 根因是这两册**物理装订错序**，
    单调性启发式修不了（它不知道该动哪一边，实测证明册67 的锚点是对的）。

v11 的先验：1998 侧**卷结构** + **实测锚点**双保险
-------------------------------------------------
关键发现（`lhm_anchor_measure.py` / `lhm_prior_v11.py`）：

  ① 1998 排印本每卷卷首有「第X卷」版式标记（3,266 条 / 360 卷），
     据此可得每卷的**精确起始韵句号**；卷号 → 起始韵句**严格递增**（360 卷无例外）。
  ② **册 k ↔ 1998 卷 (2k-1, 2k)** 的结构律成立（173/180 册），
     与实测锚点比对中位偏差仅 **-124** 韵句、MAD 112。
  ③ 用 5~9 个探针行 + RANSAC 直线共识直接实测每册锚点：
     **174/180 册测出**，每册斜率中位 1.159。

于是先验不再是「插值出来的猜测」，而是**结构 + 实测**：
    pv0 = v - (row - r0) * slope
    pv1 = v + (r1 - row) * slope
再叠加级联下界 v_floor（用先验末尾推进，杜绝正反馈）。

装订错序的处理
--------------
册66 与册67 的物理顺序与内容顺序相反。
→ 对齐按**内容顺序**（按 v 排序）进行，级联 v_floor 才能单调推进；
→ 两册的行块在输出里**按原行号存放**（row2v 的语义是「这一行对应哪句」），
  唯一的副作用是全局单调性会出现**恰好 2 处**违例（这 2 处本身是事实，
  应记入校记，不应被「单调化」抹掉）。

输出：work/lhm_align_page/line_map11.npz
"""
import os
import re
import sys
import json
import time
import argparse

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_dp import load_rows, dp_align
from lhm_align_line import load_v98_verses
from lhm_align_row7 import build_codes, sim_block, T2S
from lhm_sim2 import sim_block_band, sim_block_shift, sim_block_lcs
from lhm_align_dp9 import mark_mask, RE_VOLMARK

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base3.json"))
    ap.add_argument("--anchor", default=os.path.join(OUTDIR, "vol_anchor8.json"))
    ap.add_argument("--out", default=os.path.join(OUTDIR, "line_map12.npz"))
    ap.add_argument("--report", default=os.path.join(BASE, "logs", "lhm_align_dp12_report.json"))
    ap.add_argument("--thr", type=float, default=0.32)
    ap.add_argument("--gapr", type=float, default=0.20)
    ap.add_argument("--gapv", type=float, default=0.0)
    ap.add_argument("--pad", type=int, default=1500, help="下界侧余量")
    ap.add_argument("--pad-tail", type=int, default=400, help="上界侧余量")
    ap.add_argument("--slope", type=float, default=1.25, help="窗口容量用的兜底斜率")
    ap.add_argument("--slope-floor", type=float, default=0.95,
                    help="窗口**最小**韵句/行密度（窗口至少装得下这么多韵句）")
    ap.add_argument("--den", default="min", choices=("row", "min", "geo", "max"))
    ap.add_argument("--ckpt", default=os.path.join(OUTDIR, "_ckpt12.npz"))
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--limit-vol", type=int, default=0)
    ap.add_argument("--sim", default="lcs", choices=("lcs", "lcs2", "shift", "band", "old"),
                    help="相似度口径：lcs=最长公共子序列（★生产口径：保序+不重复计数"
                         "+容错丢字）；lcs2=LCS+位置带(W=2)；"
                         "shift=位移对齐（只容一处缺口）；"
                         "band=位置带（已证伪：不保序）；old=旧位置对计数（虚高分）")
    ap.add_argument("--band", type=int, default=2, help="位移带 / 位置带半径 W")
    ap.add_argument("--reverse-vols", default="77",
                    help="**物理倒序**的册号（逗号分隔）。"
                         "这些册的行在送进 DP 前需整体反序，"
                         "否则单调 DP 无法对齐（册77 实测倒序，回落 2,793 韵句）")
    a = ap.parse_args()

    rev_vols = set()
    for x in (a.reverse_vols or "").split(","):
        x = x.strip()
        if x:
            rev_vols.add(int(x))
    if a.sim == "lcs":
        def SIM(A, B, la, lb, dn):
            return sim_block_lcs(A, B, la, lb, dn, W=0, n_codes=len(vmap))
    elif a.sim == "lcs2":
        def SIM(A, B, la, lb, dn):
            return sim_block_lcs(A, B, la, lb, dn, W=a.band, n_codes=len(vmap))
    elif a.sim == "shift":
        def SIM(A, B, la, lb, dn):
            return sim_block_shift(A, B, la, lb, dn, W=a.band)
    elif a.sim == "band":
        def SIM(A, B, la, lb, dn):
            return sim_block_band(A, B, la, lb, dn, W=a.band)
    else:
        SIM = sim_block

    t0 = time.time()
    print("加载 ...", flush=True)
    verses = load_v98_verses(verbose=True)
    vtexts = [T2S.convert(v[1]) for v in verses]
    VB, VL, vmap = build_codes(vtexts, -1)
    n_v = len(vtexts)
    print("  1998 韵句 %d (%.0fs)" % (n_v, time.time() - t0), flush=True)

    is_volmark = np.array([bool(RE_VOLMARK.match(v[1].strip())) for v in verses])
    print("  卷标韵句 %d 条（DP 内不计分）" % int(is_volmark.sum()), flush=True)

    d = json.load(open(a.base, encoding="utf-8"))
    rows = load_rows(d["pages"])
    M = len(rows)
    rtexts = [T2S.convert(r[0]) for r in rows]
    RB, RL, _ = build_codes(rtexts, -1, vmap)
    print("  正文行 %d (%.0fs)" % (M, time.time() - t0), flush=True)

    mmask = mark_mask(rows)
    print("  册首标记行 %d 行（不参与匹配）" % int(mmask.sum()), flush=True)

    anchors = json.load(open(a.anchor, encoding="utf-8"))
    vols = []
    for f, info in anchors.items():
        if "附册" in f:
            continue
        vols.append((f, info))
    # ★ 按**内容顺序**（v 升序）处理：装订错序的册对必须这样，
    #   否则级联下界 v_floor 会被顶到下一册的韵句区，窗口被挤死。
    vols.sort(key=lambda x: x[1]["v"])
    n_vol = len(vols)
    print("  册级先验 %d 册（内容顺序）" % n_vol, flush=True)
    n_meas = sum(1 for _, i in vols if i.get("measured"))
    print("  其中实测锚点 %d 册，结构补 %d 册" % (n_meas, n_vol - n_meas), flush=True)

    row2v = np.full(M, -1, dtype=np.int32)
    vconf = np.full(M, -1.0, dtype=np.float32)
    v2row = np.full(n_v, -1, dtype=np.int32)

    v_floor = 0
    stats = []
    done_upto = -1

    if (not a.no_resume) and os.path.exists(a.ckpt):
        try:
            ck = np.load(a.ckpt, allow_pickle=True)

            def _g(k):
                return ck[k] if k in ck.files else ck[k + ".npy"]
            if int(_g("n_rows")) == M and int(_g("n_v")) == n_v and bool(_g("seq")):
                row2v = _g("row2v"); vconf = _g("vconf"); v2row = _g("v2row")
                v_floor = int(_g("v_floor")); done_upto = int(_g("done_upto"))
                st = json.loads(str(_g("stats")))
                stats = st if isinstance(st, list) else json.loads(st)
                print("  ⓘ 从检查点续跑：已完成 %d 册，v_floor=%d"
                      % (done_upto + 1, v_floor), flush=True)
        except Exception as e:
            print("  ⚠ 检查点不可用，从头跑：%r" % (e,), flush=True)
            done_upto = -1; v_floor = 0; stats = []

    for vi, (f, info) in enumerate(vols):
        if vi <= done_upto:
            continue
        if a.limit_vol and vi >= a.limit_vol:
            break
        r0, r1 = int(info["r0"]), int(info["r1"])
        Nr = r1 - r0
        if Nr < 8:
            continue
        pv0, pv1 = float(info["pv0"]), float(info["pv1"])

        # ---- 窗口：先验 ± 余量，且不早于级联下界 ----
        #   先验已由「实测锚点 + 卷结构」双重校准（中位误差 ~125 韵句），
        #   因此**不需要**像 v10 那样用 `Nr*1.25 + pad*2` 把窗口撑到 2.4 倍冗余
        #   —— 那会让相邻册的窗口大面积重叠，DP 抢下一册的韵句
        #   （实测产生 5 处单调违例）。
        #   这里只保证「窗口至少装得下本册的行」：slope_floor 是最小密度下限。
        v_lo = max(int(round(pv0)) - a.pad, v_floor)
        v_hi = min(n_v, int(round(pv1)) + a.pad_tail)
        need = int(round(Nr * a.slope_floor))
        v_hi = max(v_hi, min(n_v, v_lo + need))
        if v_hi <= v_lo:
            v_hi = min(n_v, v_lo + Nr)

        # ---- 行序：物理倒序的册需**反序**送进 DP ----
        #   册77 的装帧是「卷154 → 卷153」的反序（实测回落 2,793 韵句），
        #   单调 DP 只能走递增方向 ⇒ 必须先把行反序，DP 才对得上。
        #   结果仍按**原行号**写回（row2v 语义不变）。
        rr_list = list(range(r0, r1))
        is_rev = info.get("vol") in rev_vols
        if is_rev:
            rr_list = rr_list[::-1]
        rr_arr = np.array(rr_list, dtype=np.int64)

        S = SIM(RB[rr_arr], VB[v_lo:v_hi], RL[rr_arr], VL[v_lo:v_hi], a.den)
        vm = is_volmark[v_lo:v_hi]
        if vm.any():
            S[:, vm] = 0.0
        mm = mmask[rr_arr]
        if mm.any():
            S[mm, :] = 0.0
        row2v_loc, conf = dp_align(S, a.thr, a.gapr, a.gapv)
        matched = int((row2v_loc >= 0).sum())
        for i in range(Nr):
            j = row2v_loc[i]
            if j >= 0:
                ri = int(rr_arr[i])
                row2v[ri] = v_lo + j
                vconf[ri] = conf[i]
                v2row[v_lo + j] = ri
        mc = conf[row2v_loc >= 0] if matched else np.array([0.0])
        p10, p50, p90 = (float(np.percentile(mc, 10)), float(np.percentile(mc, 50)),
                         float(np.percentile(mc, 90)))

        # ---- 级联推进：用**先验末尾**，不用实际匹配末位（杜绝正反馈）----
        v_floor = max(v_floor, int(round(pv1)) + 1)

        stats.append({"f": f, "vol": info.get("vol"), "r0": r0, "r1": r1, "rows": Nr,
                      "v_lo": v_lo, "v_hi": v_hi,
                      "pv0": int(round(pv0)), "pv1": int(round(pv1)),
                      "anchor_v": int(info["v"]),                       "measured": bool(info.get("measured")),
                      "transposed": bool(info.get("transposed")),
                      "reversed": bool(is_rev),
                      "matched": matched, "match_rate": round(matched / max(1, Nr), 4),
                      "mean_sim": round(float(mc.mean()), 4),
                      "p10": round(p10, 4), "p50": round(p50, 4), "p90": round(p90, 4),
                      "last_v": int(v_lo + row2v_loc.max()) if matched else -1})
        print("  册%3d/%d %-26s 行%6d..%6d V%7d..%7d 匹配%5d (%.1f%%) 均值%.3f "
              "[p10 %.2f p50 %.2f p90 %.2f]%s%s"
              % (vi + 1, n_vol, f[:26], r0, r1, v_lo, v_hi,
                 matched, 100.0 * matched / max(1, Nr), mc.mean(), p10, p50, p90,
                 "  ★装订错序" if info.get("transposed") else "",
                 "  ★册内倒序" if is_rev else ""),
              flush=True)
        del S

        try:
            os.makedirs(os.path.dirname(a.ckpt), exist_ok=True)
            np.savez(a.ckpt, row2v=row2v, vconf=vconf, v2row=v2row,
                     n_rows=np.int64(M), n_v=np.int64(n_v),
                     v_floor=np.int64(v_floor), done_upto=np.int64(vi),
                     seq=np.int64(1),
                     stats=np.array(json.dumps(stats, ensure_ascii=False)))
        except Exception as e:
            print("  ⚠ 检查点落盘失败：%r" % (e,), flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    rowmeta = np.array([[r[1], r[2]] for r in rows], dtype=np.int32)
    np.savez_compressed(a.out, row2v=row2v, v2row=v2row, vconf=vconf, rowmeta=rowmeta)
    nmatch = int((row2v >= 0).sum())
    seq = row2v[row2v >= 0]
    dec = int((np.diff(seq) <= 0).sum())
    print("\n对齐行 %d / %d（%.2f%%），覆盖韵句 %d / %d（%.2f%%），用时 %.0fs"
          % (nmatch, M, 100.0 * nmatch / max(1, M),
             int((v2row >= 0).sum()), n_v,
             100.0 * (v2row >= 0).sum() / n_v, time.time() - t0))
    print("  全局单调性违例：%d 处 %s" % (dec, "✓" if dec == 0 else
                                          "（预期恰为装订错序的 2 处）"))
    if nmatch:
        print("  匹配对相似度：中位 %.3f，均值 %.3f，<0.34 占 %.2f%%"
              % (float(np.median(vconf[row2v >= 0])), float(vconf[row2v >= 0].mean()),
                 100.0 * float((vconf[row2v >= 0] < 0.34).mean())))
    low = [s for s in stats if s["match_rate"] < 0.90]
    print("  命中率 <90%% 的册：%d %s" % (len(low), [(s["vol"], s["match_rate"]) for s in low][:14]))
    print("  -> %s" % a.out)
    with open(a.report, "w", encoding="utf-8") as fh:
        json.dump({"rows": M, "verses": n_v, "matched": nmatch,
                   "match_rate": round(nmatch / max(1, M), 4),
                   "thr": a.thr, "gapr": a.gapr, "gapv": a.gapv,
                   "pad": a.pad, "pad_tail": a.pad_tail, "den": a.den,
                   "mono_violations": dec,
                   "volmarks": int(is_volmark.sum()),
                   "measured_anchors": n_meas,
                   "per_vol": stats}, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
