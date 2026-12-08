# -*- coding: utf-8 -*-
"""《榴花梦》对齐器 **相似度口径 A/B 实验台**。

目的
----
在**同一窗口、同一先验、同一 DP 参数**下，把四种相似度口径跑一遍，
用**独立判定器**（归一化编辑距离，四口径都没用它）评估匹配精度，
并导出人工抽检样本。

四口径
------
| key | 函数 | 语义 |
|---|---|---|
| old   | `sim_block`        | 旧位置对计数（非二部匹配 ⇒ 虚高分） |
| band  | `sim_block_band`   | 位置带（带内不保序 ⇒ 假高分），**已证伪** |
| shift | `sim_block_shift`  | 位移对齐（保序 + 不重复计数，但**只容一处缺口**） |
| lcs   | `sim_block_lcs`    | 最长公共子序列（保序 + 不重复计数 + 容错任意处丢字）★ |
| lcs2  | `sim_block_lcs W=2`| LCS + 位置带约束 |

判定器
------
`lev_sim = 1 - dist / max(len(row), len(verse))`（归一化 Levenshtein）——
与四口径的评分机制**完全独立**，用来当"真值代理"。

跑法（环境 A，有 numpy/opencc）：
  D:/Python/Python314/python.exe ab_lhm_sim.py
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


# --------------------------------------------------------------------------
# 独立判定器：归一化 Levenshtein
# --------------------------------------------------------------------------
def lev_sim(a, b):
    """1 - dist/max(len) ；空串特殊处理。"""
    if not a and not b:
        return 1.0
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0.0
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                         prev[j - 1] + (0 if ca == b[j - 1] else 1))
        prev = cur
    return 1.0 - prev[lb] / max(la, lb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base3.json"))
    ap.add_argument("--anchor", default=os.path.join(OUTDIR, "vol_anchor8.json"))
    ap.add_argument("--vols", default="1,2,66,67,77,97,165,180",
                    help="要测试的册号（逗号分隔）")
    ap.add_argument("--sims", default="old,band,shift,lcs,lcs2")
    ap.add_argument("--thr", type=float, default=0.32)
    ap.add_argument("--gapr", type=float, default=0.20)
    ap.add_argument("--gapv", type=float, default=0.0)
    ap.add_argument("--pad", type=int, default=1500)
    ap.add_argument("--pad-tail", type=int, default=400)
    ap.add_argument("--slope-floor", type=float, default=0.95)
    ap.add_argument("--den", default="min")
    ap.add_argument("--reverse-vols", default="77")
    ap.add_argument("--dump", default=os.path.join(BASE, "logs", "lhm_ab_spotcheck.txt"))
    ap.add_argument("--nspot", type=int, default=12)
    a = ap.parse_args()

    target = set(int(x) for x in a.vols.split(",") if x.strip())
    sims = [x.strip() for x in a.sims.split(",") if x.strip()]
    rev_vols = set(int(x) for x in (a.reverse_vols or "").split(",") if x.strip())

    t0 = time.time()
    print("加载 ...", flush=True)
    verses = load_v98_verses(verbose=True)
    vtexts = [T2S.convert(v[1]) for v in verses]
    VB, VL, vmap = build_codes(vtexts, -1)
    n_v = len(vtexts)
    n_codes = len(vmap)
    print("  1998 韵句 %d（码表 %d 字）  %.0fs" % (n_v, n_codes, time.time() - t0), flush=True)

    is_volmark = np.array([bool(RE_VOLMARK.match(v[1].strip())) for v in verses])

    d = json.load(open(a.base, encoding="utf-8"))
    rows = load_rows(d["pages"])
    M = len(rows)
    rtexts = [T2S.convert(r[0]) for r in rows]
    RB, RL, _ = build_codes(rtexts, -1, vmap)
    print("  正文行 %d  %.0fs" % (M, time.time() - t0), flush=True)

    mmask = mark_mask(rows)

    anchors = json.load(open(a.anchor, encoding="utf-8"))
    vols = [(f, i) for f, i in anchors.items() if "附册" not in f]
    vols.sort(key=lambda x: x[1]["v"])          # 内容顺序
    # 级联下界：v_floor(k) = max{ round(pv1)+1 : 在 k 之前的册 }
    pvs = [float(i["pv1"]) for _, i in vols]
    floor_before = []
    cur = 0
    for p in pvs:
        floor_before.append(cur)
        cur = max(cur, int(round(p)) + 1)

    print("\n" + "=" * 104)
    print("相似度口径 A/B —— 每册独立窗口，thr=%.2f gapr=%.2f den=%s" % (a.thr, a.gapr, a.den))
    print("=" * 104)

    out_rows = []
    dump = []
    for vi, (f, info) in enumerate(vols):
        if info.get("vol") not in target:
            continue
        r0, r1 = int(info["r0"]), int(info["r1"])
        Nr = r1 - r0
        if Nr < 8:
            continue
        pv0, pv1 = float(info["pv0"]), float(info["pv1"])
        v_floor = floor_before[vi]
        v_lo = max(int(round(pv0)) - a.pad, v_floor)
        v_hi = min(n_v, int(round(pv1)) + a.pad_tail)
        v_hi = max(v_hi, min(n_v, v_lo + int(round(Nr * a.slope_floor))))
        if v_hi <= v_lo:
            v_hi = min(n_v, v_lo + Nr)

        rr_list = list(range(r0, r1))
        is_rev = info.get("vol") in rev_vols
        if is_rev:
            rr_list = rr_list[::-1]
        rr = np.array(rr_list, dtype=np.int64)

        print("\n▎册%-4d 行%6d..%6d（%d 行） 窗口 V%7d..%7d（%d 句）%s"
              % (info.get("vol"), r0, r1, Nr, v_lo, v_hi, v_hi - v_lo,
                 "  ★册内倒序" if is_rev else ""))

        ref_map = None
        for sk in sims:
            ts = time.time()
            if sk == "old":
                S = sim_block(RB[rr], VB[v_lo:v_hi], RL[rr], VL[v_lo:v_hi], a.den)
            elif sk == "band":
                S = sim_block_band(RB[rr], VB[v_lo:v_hi], RL[rr], VL[v_lo:v_hi], a.den, W=2)
            elif sk == "shift":
                S = sim_block_shift(RB[rr], VB[v_lo:v_hi], RL[rr], VL[v_lo:v_hi], a.den, W=2)
            elif sk == "lcs":
                S = sim_block_lcs(RB[rr], VB[v_lo:v_hi], RL[rr], VL[v_lo:v_hi],
                                  a.den, W=0, n_codes=n_codes)
            elif sk == "lcs2":
                S = sim_block_lcs(RB[rr], VB[v_lo:v_hi], RL[rr], VL[v_lo:v_hi],
                                  a.den, W=2, n_codes=n_codes)
            else:
                continue
            vm = is_volmark[v_lo:v_hi]
            if vm.any():
                S[:, vm] = 0.0
            mm = mmask[rr]
            if mm.any():
                S[mm, :] = 0.0
            r2v, conf = dp_align(S, a.thr, a.gapr, a.gapv)
            matched = int((r2v >= 0).sum())

            # 判定器（独立）：对每个匹配对算归一化编辑距离
            js = np.where(r2v >= 0)[0]
            judg = np.array([lev_sim(rtexts[rr[i]], vtexts[v_lo + r2v[i]])
                             for i in js]) if len(js) else np.array([0.0])
            # 单调违例（内容顺序）
            seq = v_lo + r2v[js]
            viol = int((np.diff(seq) <= 0).sum()) if len(seq) > 1 else 0
            # 与参考口径（第一个 sim）的一致率
            agree = ""
            if ref_map is None:
                ref_map = r2v.copy()
            else:
                both = (r2v >= 0) & (ref_map >= 0)
                agree = "  与%s一致 %.1f%%" % (sims[0],
                                              100.0 * float((r2v[both] == ref_map[both]).mean())
                                              if both.any() else 0.0)

            out_rows.append({"vol": info.get("vol"), "sim": sk, "matched": matched,
                             "rows": Nr, "rate": round(matched / max(1, Nr), 4),
                             "viol": viol,
                             "conf_p50": round(float(np.median(conf[r2v >= 0])), 4) if matched else 0.0,
                             "judge_p50": round(float(np.median(judg)), 4),
                             "judge_ge60": round(float((judg >= 0.6).mean()), 4) if len(judg) else 0.0,
                             "judge_ge80": round(float((judg >= 0.8).mean()), 4) if len(judg) else 0.0})
            print("   %-6s 匹配 %5d (%.1f%%)  单调违例 %4d  conf中位 %.3f  "
                  "判定中位 %.3f  判定≥0.6 %5.1f%%  ≥0.8 %5.1f%%  %.0fs%s"
                  % (sk, matched, 100.0 * matched / max(1, Nr), viol,
                     out_rows[-1]["conf_p50"], out_rows[-1]["judge_p50"],
                     100.0 * out_rows[-1]["judge_ge60"], 100.0 * out_rows[-1]["judge_ge80"],
                     time.time() - ts, agree))

            # 人工抽检：均匀取样
            if len(js):
                step = max(1, len(js) // a.nspot)
                for k in range(0, len(js), step):
                    if len([x for x in dump if x["vol"] == info.get("vol") and x["sim"] == sk]) >= a.nspot:
                        break
                    i = js[k]
                    dump.append({"vol": info.get("vol"), "sim": sk,
                                 "row": rtexts[rr[i]], "verse": vtexts[v_lo + r2v[i]],
                                 "judge": round(lev_sim(rtexts[rr[i]], vtexts[v_lo + r2v[i]]), 3),
                                 "conf": round(float(conf[i]), 3)})
            del S

    # ---- 汇总 ----
    print("\n" + "=" * 104)
    print("汇总（按口径）")
    print("=" * 104)
    print("%-8s %6s %8s %8s %10s %10s %10s" %
          ("口径", "册数", "平均匹配率", "平均违例", "conf中位", "判定中位", "判定≥0.6"))
    for sk in sims:
        rs = [o for o in out_rows if o["sim"] == sk]
        if not rs:
            continue
        print("%-8s %6d %11.2f%% %8.1f %10.3f %10.3f %9.1f%%" % (
            sk, len(rs), 100.0 * float(np.mean([o["rate"] for o in rs])),
            float(np.mean([o["viol"] for o in rs])),
            float(np.median([o["conf_p50"] for o in rs])),
            float(np.median([o["judge_p50"] for o in rs])),
            100.0 * float(np.mean([o["judge_ge60"] for o in rs]))))

    os.makedirs(os.path.dirname(a.dump), exist_ok=True)
    with open(a.dump, "w", encoding="utf-8") as fh:
        fh.write("# 人工抽检样本（判定器 = 归一化 Levenshtein，独立于四种评分口径）\n")
        cur_v = None
        for o in dump:
            if o["vol"] != cur_v:
                cur_v = o["vol"]
                fh.write("\n===== 册%s =====\n" % cur_v)
            fh.write("  [%s] 判定=%.3f conf=%.3f\n    行  ：%s\n    韵句：%s\n"
                     % (o["sim"], o["judge"], o["conf"], o["row"], o["verse"]))
    print("\n抽检样本 -> %s" % a.dump)
    with open(os.path.join(BASE, "logs", "lhm_ab_sims.json"), "w", encoding="utf-8") as fh:
        json.dump(out_rows, fh, ensure_ascii=False, indent=1)
    print("总耗时 %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
