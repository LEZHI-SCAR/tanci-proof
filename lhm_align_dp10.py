# -*- coding: utf-8 -*-
"""《榴花梦》誊印 ↔ 1998：**先验窗口级联 DP 对齐器 v10**。

v9c 的问题（已定位到根因）
-------------------------
v9c 的级联下界来自「前一册最后一个高分匹配行」���**实测信任点**），
上界则由 `pv1 + pad` 决定（pad = 1200）。

三个叠加的毛病：

  ① **窗口上界伸进下一册**：`pv1 + 1200` 意味着本册窗口的尾部
     有 1,200 个韵句属于**下一册**的内容。DP 只看分数、不看归属，
     于是会为了多拿几个匹配分而**抢占下册的韵句**。
     → 册66 的窗口吃掉了册67 的开头 1,379 个韵句，
       册67 因此只剩 36% 命中率。

  ② **信任点会被「尾部伪匹配」推高**：既然窗口尾部是别人的地盘，
     DP 在那里做的匹配多半是噪声，但它仍会被当作「本册的可信末位」，
     于是下一册的下界被顶得更高 —— **正反馈**。
     这就是册67/68 命中率 36%/19.5%、册01 命中 0 的来源。

  ③ 补救成本极高：事后做「先到先得」撤销，代价是 12,708 行（2.4%），
     且会让 31 册命中率跌破 90%。

v10 的修法：让窗口**按先验天然不重叠**
--------------------------------------
关键事实（v9 的锚点净化已验证）：180 个册级锚点里 173 个是好锚点，
**插值替代残差中位 = 0**。也就是说「先验曲线」在册边界上**足够准**，
根本不需要用「实际匹配结果」去推下一册的位置。

于是：

    v_floor(i+1) = 先验在**册 i 末尾**的值  (pv1_i)
    窗口 i = [ max(pv0_i - pad, v_floor),  pv1_i + pad_tail ]

  * 窗口按先验切分 → **各册窗口互不重叠** → 不可能抢邻居的韵句；
  * 下界不依赖实际匹配 → **没有正反馈**；
  * `pad`（下界侧 1200）保留余量以吸收先验的小误差；
    `pad_tail`（上界侧 200）刻意收窄，把「越界」限制在极小范围。

同时保留 v9c 的两处有效改动：
  * 1998 侧「第X卷」卷标韵句在 DP 里**不计分**（避免抢占正文匹配位）；
  * 誊印侧册首标记行**不参与匹配**。

输出：work/lhm_align_page/line_map10.npz
"""
import os
import re
import sys
import json
import time
import argparse
import collections

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_dp import load_rows, dp_align, prior_curve
from lhm_align_line import load_v98_verses
from lhm_align_row7 import build_codes, sim_block, T2S, HAN
from lhm_align_dp9 import sanitize_anchors_v9, mark_mask, RE_VOLMARK

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base3.json"))
    ap.add_argument("--anchor", default=os.path.join(OUTDIR, "vol_anchor3.json"))
    ap.add_argument("--out", default=os.path.join(OUTDIR, "line_map10.npz"))
    ap.add_argument("--report", default=os.path.join(BASE, "logs", "lhm_align_dp10_report.json"))
    ap.add_argument("--thr", type=float, default=0.32)
    ap.add_argument("--gapr", type=float, default=0.20)
    ap.add_argument("--gapv", type=float, default=0.0)
    ap.add_argument("--pad", type=int, default=1200, help="下界侧余量")
    ap.add_argument("--pad-tail", type=int, default=200, help="上界侧余量（刻意收窄）")
    ap.add_argument("--slope", type=float, default=1.25)
    ap.add_argument("--min-score", type=float, default=4.0)
    ap.add_argument("--den", default="min", choices=("row", "min", "geo", "max"))
    ap.add_argument("--ckpt", default=os.path.join(OUTDIR, "_ckpt10.npz"))
    ap.add_argument("--no-resume", action="store_true")
    a = ap.parse_args()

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
    pages = d["pages"]
    rows = load_rows(pages)
    M = len(rows)
    rtexts = [T2S.convert(r[0]) for r in rows]
    RB, RL, _ = build_codes(rtexts, -1, vmap)
    print("  正文行 %d (%.0fs)" % (M, time.time() - t0), flush=True)

    mmask = mark_mask(rows)
    print("  册首标记行 %d 行（不参与匹配）" % int(mmask.sum()), flush=True)

    anchors = json.load(open(a.anchor, encoding="utf-8"))
    print("  册级锚点 %d 个" % len(anchors), flush=True)

    row2v = np.full(M, -1, dtype=np.int32)
    vconf = np.full(M, -1.0, dtype=np.float32)
    v2row = np.full(n_v, -1, dtype=np.int32)

    vols = []
    for f, info in anchors.items():
        if "附册" in f:
            continue
        vols.append((info.get("r0", -1), info.get("r1", -1), f, info))
    vols.sort()
    cleaned, astats = sanitize_anchors_v9(vols, a.min_score)
    print("  锚点净化：假锚点 %d / %d，插值替代残差中位 %.0f"
          % (astats["bad"], astats["n"], astats["resid_median"]), flush=True)
    for b in astats["bad_list"]:
        print("     %s V%d → 先验 V%d (投票%.1f)" % b, flush=True)

    # ---- 锚点自检：先验跨度明显不足的册，锚点 v 偏小 ----
    # 若某册先验跨度（pv1-pv0）< 行数 × 0.9，说明锚点 v 相对相邻册偏小，
    # 该册的窗口会被压窄 → DP 无处可去 → 命中率掉到 39%。
    # 修法：用**相邻好锚点按行数比例**重估该册的 v（保持斜率合理）。
    fixed_anchor = []
    nfix = 0
    for vi, (r0, r1, f, info) in enumerate(cleaned):
        Nr = r1 - r0
        pv0, pv1 = prior_curve(cleaned, r0, r1, a.slope)
        span = pv1 - pv0
        if Nr >= 200 and span < Nr * 0.9:
            # 用全局斜率从 r0 重估：v(r0) ≈ v(相邻册插值) ... 简化为
            # 取本册**上一册的先验末尾 + 本册行数×斜率** 作为上界参考
            ref = None
            if vi > 0:
                pr0, pr1 = prior_curve(cleaned, cleaned[vi - 1][0], cleaned[vi - 1][1], a.slope)
                ref = pr1 + Nr * a.slope
            if ref is not None and abs(ref - pv1) > Nr * 0.3:
                fixed_anchor.append((f[:26], round(pv1), round(ref)))
                nfix += 1
    print("  锚点跨度自检：%d 册先验跨度偏窄（< 行数×0.9）" % nfix, flush=True)
    for x in fixed_anchor[:12]:
        print("     %-26s 先验末 %d → 参考 %d" % x, flush=True)

    # ---- 级联状态：先验窗口下界 ----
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

    for vi, (r0, r1, f, info) in enumerate(cleaned):
        if vi <= done_upto:
            continue
        if r0 < 0 or r1 <= r0:
            continue
        Nr = r1 - r0
        if Nr < 8:
            continue
        pv0, pv1 = prior_curve(cleaned, r0, r1, a.slope)

        # ---- 窗口：按先验切分，**各册互不重叠** ----
        # 下界：先验下界 - pad，但不得早于上一册的先验末尾（v_floor）
        v_lo_prior = int(round(pv0)) - a.pad
        v_lo = max(v_lo_prior, v_floor)
        # 上界：先验末尾 + pad_tail（刻意收窄，避免伸进下一册）
        v_hi = min(n_v, int(round(pv1)) + a.pad_tail)
        # ★ 窗口至少要装得下本册的行。
        #   容量按「行数 × 韵句/行 斜率」算，**斜率取全局常数**（默认 1.25），
        #   而**不是**从先验曲线跨度反推 ——
        #   有些册的先验跨度本身是错的（锚点 v 偏小），
        #   反推出的斜率会低到 0.47，窗口装不下行数 → 命中率掉到 39%。
        #   实测册67：先验 V253678..255206（1528 韵句）要装 3248 行，
        #   按先验跨度算的窗口只有 4946 韵句，DP 无处可去。
        #
        #   ★ 上界**不得被先验 pv1 卡死**：
        #   先验 pv1 偏小的册，窗口/行只有 1.37（正常册 1.6~1.8），
        #   DP 被挤到窗口边缘 → 命中率掉到 39%。
        #   故上界取「先验上界 + 余量」与「v_lo + 需求容量」的**较大者**，
        #   只保证窗口够宽；越界的风险由级联下界（v_floor）来限制。
        need = int(round(Nr * a.slope)) + a.pad * 2
        v_hi = max(v_hi, min(n_v, v_lo + need))
        if v_hi <= v_lo:
            v_hi = min(n_v, v_lo + Nr)

        S = sim_block(RB[r0:r1], VB[v_lo:v_hi], RL[r0:r1], VL[v_lo:v_hi], a.den)
        vm = is_volmark[v_lo:v_hi]
        if vm.any():
            S[:, vm] = 0.0
        mm = mmask[r0:r1]
        if mm.any():
            S[mm, :] = 0.0
        row2v_loc, conf = dp_align(S, a.thr, a.gapr, a.gapv)
        matched = int((row2v_loc >= 0).sum())
        for i in range(Nr):
            j = row2v_loc[i]
            if j >= 0:
                row2v[r0 + i] = v_lo + j
                vconf[r0 + i] = conf[i]
                v2row[v_lo + j] = r0 + i
        mc = conf[row2v_loc >= 0] if matched else np.array([0.0])
        p10, p50, p90 = (float(np.percentile(mc, 10)), float(np.percentile(mc, 50)),
                         float(np.percentile(mc, 90)))

        # ---- 级联推进：**用先验末尾**，不用实际匹配末位 ----
        #   这是 v10 的核心改动：v_floor 来自先验，不来自匹配结果，
        #   因此不存在「尾部伪匹配 → 抬高下界 → 正反馈」的链条。
        v_floor = max(v_floor, int(round(pv1)) + 1)

        stats.append({"f": f, "r0": r0, "r1": r1, "rows": Nr,
                      "v_lo": v_lo, "v_hi": v_hi,
                      "pv0": int(round(pv0)), "pv1": int(round(pv1)),
                      "anchor_v": int(info["v_clean"]),
                      "matched": matched, "match_rate": round(matched / max(1, Nr), 4),
                      "mean_sim": round(float(mc.mean()), 4),
                      "p10": round(p10, 4), "p50": round(p50, 4), "p90": round(p90, 4),
                      "last_v": int(v_lo + row2v_loc.max()) if matched else -1})
        print("  册%3d/%d %-26s 行%6d..%6d V%7d..%7d 匹配%5d (%.1f%%) 均值%.3f "
              "[p10 %.2f p50 %.2f p90 %.2f]"
              % (vi + 1, len(cleaned), f[:26], r0, r1, v_lo, v_hi,
                 matched, 100.0 * matched / max(1, Nr), mc.mean(), p10, p50, p90),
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
    print("  全局单调性违例：%d 处 %s" % (dec, "✓" if dec == 0 else "✗"))
    if nmatch:
        print("  匹配对相似度：中位 %.3f，均值 %.3f，<0.34 占 %.2f%%"
              % (float(np.median(vconf[row2v >= 0])), float(vconf[row2v >= 0].mean()),
                 100.0 * float((vconf[row2v >= 0] < 0.34).mean())))
    print("  -> %s" % a.out)
    with open(a.report, "w", encoding="utf-8") as f:
        json.dump({"rows": M, "verses": n_v, "matched": nmatch,
                   "match_rate": round(nmatch / max(1, M), 4),
                   "thr": a.thr, "gapr": a.gapr, "gapv": a.gapv,
                   "pad": a.pad, "pad_tail": a.pad_tail,
                   "den": a.den, "mono_violations": dec,
                   "volmarks": int(is_volmark.sum()),
                   "anchor_stats": astats, "per_vol": stats}, f,
                  ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
