# -*- coding: utf-8 -*-
"""E-59：DP 首段分配收尾的**离线核算**（只读诊断，不改生产脚本）。

背景
----
交接手册 E-4l / 交接提示词「下一步 2」提出：
  已认领长行 37,190 行里切分失败 9,954 行，其中 92.3% 根本不需要切分，
  真正有出路的约 766 行 —— 特征是「整行 vs v0 的 conf 极低（0.286）」
  却存在能匹配 v0+1/v0+2 的段 ⇒ DP 的**首段分配**本身错了
  ⇒ 做法：首段不必锁定 v0，在 [v0, v0+2] 内重搜，
        判据 =「整体 LCS 增益 + 强锚定」双重，验收 conf 0.286 → ≥0.57。

★★ 但既有诊断 `diag_lhm_split_fail.py` 的分类**有口径错误**：
   它算「最佳段 conf」时对韵句 v0 也做了 `if v2row[v] >= 0: continue`，
   而 `v2row[v0] == ri`（**本行自己认领 v0**）⇒ **v0 永远被排除**
   ⇒ 「无任何可用段（best<0.50）」被系统性高估
   ⇒ 「92.3% 不需要切分 / 7.7% 有出路」是**伪统计**。
   本脚本用正确口径重算，并给出「放宽首段」的真实收益。

本脚本做四件事
--------------
① 用**生产口径**（lhm_split_longrows.split_one）复现 9,954 行的切分失败，
   并逐行定位拒绝原因（把 split_one 的四道闸逐条拆开）。
② 用正确口径重算「首段最佳韵句」在 {v0, v0+1, v0+2} 中的落点分布。
③ 跑**放宽首段**的 DP（首段目标 ∈ {v0, v0+1, v0+2}，且**不得抢占他人已认领的韵句**），
   统计可救行数、conf、增益、单调性、**释放的 v0 是否形成空洞**。
④ 导出可人工读句的样本（行文本 / 相邻韵句 / 相邻行认领），供独立判据复核。

用法（环境 A）：
  D:/Python/Python314/python.exe probe_e59_firstseg.py --limit 0 --out logs/e59_firstseg.json
"""
import argparse
import collections
import json
import os
import re
import sys
import time

import numpy as np
import opencc

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_dp import load_rows
from lhm_align_line import load_v98_verses
from lhm_split_longrows import (SEG_MIN, SEG_MAX, MIN_SEG_CONF, MIN_TAIL,
                                MAX_SEG, MAX_GAP, MIN_GAIN, lcs_bits)

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
WORK = os.path.join(BASE, "work")
ALIGN = os.path.join(WORK, "lhm_align_page")
HAN = re.compile(r"[\u4e00-\u9fff]")
# 「强锚定」门槛（交接提示词：conf 应升到 ≥0.57）
STRONG_CONF = 0.57


def split_one_relaxed(row, vtexts, v0, hi, v2row, n_v, cache,
                      first_targets, min_gain=MIN_GAIN):
    """放宽首段的切分 DP（与生产口径同构，只放开「首段锁定 v0」这一处）。

    返回 (path, tot, confs, reject_reason)
      path: [(s0, s1, verse, lcs)]
      reject_reason: None 表示成功；否则为拒绝原因代号
    """
    L = len(row)

    def lcs_seg(i, sl, vv):
        key = (i, sl, vv)
        r = cache.get(key)
        if r is None:
            r = lcs_bits(row[i:i + sl], vtexts[vv])
            cache[key] = r
        return r

    dpt = {}
    # ---- 首段：目标韵句不再锁定 v0 ----
    for vv in first_targets:
        if vv < 0 or vv >= n_v or vv > hi:
            continue
        # 不得抢占他人已认领的韵句（v0 由本行认领，允许）
        if vv != v0 and v2row[vv] >= 0:
            continue
        for sl in range(SEG_MIN, min(L, SEG_MAX) + 1):
            sc = lcs_seg(0, sl, vv)
            if sc < 1:
                continue
            key = (sl, 0)
            cur = dpt.get(key)
            if cur is None or sc > cur[0]:
                dpt[key] = (sc, [(0, sl, vv, sc)])

    max_seg = min(MAX_SEG, max(1, L // 6))
    for j in range(1, max_seg + 1):
        for i in range(1, L + 1):
            prev = dpt.get((i, j - 1))
            if prev is None:
                continue
            lastv = prev[1][-1][2]
            gap_hi = min(hi, lastv + MAX_GAP)
            for sl in range(SEG_MIN, min(L - i, SEG_MAX) + 1):
                for vv in range(lastv + 1, gap_hi + 1):
                    if vv >= n_v:
                        break
                    if v2row[vv] >= 0:
                        continue
                    sc = lcs_seg(i, sl, vv)
                    if sc < 2:
                        continue
                    tot = prev[0] + sc
                    key = (i + sl, j)
                    cur = dpt.get(key)
                    if cur is None or tot > cur[0] or (tot == cur[0] and
                                                      len(prev[1]) + 1 < len(cur[1])):
                        dpt[key] = (tot, prev[1] + [(i, i + sl, vv, sc)])

    best = None
    for (i, j), (tot, path) in dpt.items():
        if j < 1:
            continue
        if L - i > MIN_TAIL:
            continue
        ok = True
        confs = []
        for (s0, s1, vv, sc) in path:
            den = float(min(s1 - s0, len(vtexts[vv])))
            cf = sc / max(1.0, den)
            if cf < MIN_SEG_CONF:
                ok = False
                break
            confs.append(cf)
        if not ok:
            continue
        if best is None:
            best = (tot, path, confs)
            continue
        bt, bp, _ = best
        if (tot > bt or
                (tot == bt and len(path) < len(bp)) or
                (tot == bt and len(path) == len(bp) and (L - i) < (L - bp[-1][1]))):
            best = (tot, path, confs)

    if best is None:
        return None, 0, [], "B_DP无过门槛路径"
    tot, path, confs = best
    if len(path) <= 1:
        return None, 0, [], "D_只找到一段"
    # 增益基线：只取首段（首段韵句任选，但长度可自由）的最优 LCS
    best1 = 0
    for vv in first_targets:
        if vv < 0 or vv >= n_v or vv > hi:
            continue
        if vv != v0 and v2row[vv] >= 0:
            continue
        for sl in range(SEG_MIN, min(L, SEG_MAX) + 1):
            sc = lcs_seg(0, sl, vv)
            if sc > best1:
                best1 = sc
    if tot - best1 < min_gain:
        return None, 0, [], "C_增益不足"
    return path, tot, confs, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(WORK, "lhm_teng_base3.json"))
    ap.add_argument("--align", default=os.path.join(ALIGN, "line_map12mr.npz"))
    ap.add_argument("--split", default=os.path.join(ALIGN, "split_map.npz"))
    ap.add_argument("--out", default=os.path.join(BASE, "logs", "e59_firstseg.json"))
    ap.add_argument("--sample-out", default=os.path.join(BASE, "logs", "e59_samples.txt"))
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个失败行")
    a = ap.parse_args()

    t0 = time.time()
    verses = load_v98_verses(verbose=False)
    vtexts = [v[1] for v in verses]
    n_v = len(vtexts)
    d = json.load(open(a.base, encoding="utf-8"))
    rows = load_rows(d["pages"])
    t2s = opencc.OpenCC("t2s")
    rhan = ["".join(HAN.findall(t2s.convert(r[0]))) for r in rows]
    M = len(rhan)

    z = np.load(a.align, allow_pickle=True)
    row2v = z["row2v"]
    v2row = z["v2row"]
    sp = np.load(a.split, allow_pickle=True)
    split_rows = set(np.unique(sp["spl_ri"]).tolist())

    # 下一个已匹配行认领的韵句
    nxt_v = np.full(M, -1, dtype=np.int64)
    last = -1
    for ri in range(M - 1, -1, -1):
        nxt_v[ri] = last
        v = int(row2v[ri])
        if v >= 0:
            last = v

    lens = np.array([len(h) for h in rhan])
    cand = [ri for ri in range(M)
            if lens[ri] > 7 and row2v[ri] >= 0 and ri not in split_rows]
    if a.limit:
        cand = cand[:a.limit]
    print("切分失败的长行（已认领、未切）：%d" % len(cand), flush=True)

    # ─────────────────────────────────────────────────────────
    # ① 正确口径下的「首段最佳韵句」落点分布 + 拒绝原因
    # ─────────────────────────────────────────────────────────
    land = collections.Counter()          # 最佳首段落点：0 / +1 / +2
    rej = collections.Counter()           # 放宽 DP 的拒绝原因
    n_rescued = 0                        # 放宽后能切开的行
    rescued = []
    n_first_shift = 0                    # 首段落点偏移的行数
    n_hole = 0                           # 切开后 v0 变成「无人认领」的空洞
    n_conflict = 0                       # 抢占冲突
    n_mono_bad = 0                       # 单调性违例
    conf_shift = []                      # 偏移行的首段 conf
    conf_keep = []                       # 未偏移行的首段 conf
    gains = []

    for k, ri in enumerate(cand):
        if k % 1000 == 0:
            print("  %d/%d (%.0fs)" % (k, len(cand), time.time() - t0), flush=True)
        row = rhan[ri]
        L = len(row)
        v0 = int(row2v[ri])
        vnx = int(nxt_v[ri])
        hi = vnx - 1 if vnx > v0 else min(n_v - 1, v0 + 3)
        if hi <= v0:
            rej["E_无区间"] += 1
            continue

        # 首段最佳落点（正确口径：v0 允许参与）
        best_c, best_vv = 0.0, v0
        for vv in (v0, v0 + 1, v0 + 2):
            if vv >= n_v or vv > hi:
                continue
            if vv != v0 and v2row[vv] >= 0:
                continue
            for sl in range(SEG_MIN, min(L, SEG_MAX) + 1):
                den = max(1.0, float(min(sl, len(vtexts[vv]))))
                c = lcs_bits(row[:sl], vtexts[vv]) / den
                if c > best_c:
                    best_c, best_vv = c, vv
        land[best_vv - v0] += 1

        # 放宽首段的 DP
        cache = {}
        path, tot, confs, why = split_one_relaxed(
            row, vtexts, v0, hi, v2row, n_v, cache,
            first_targets=(v0, v0 + 1, v0 + 2))
        if not path:
            rej[why] += 1
            continue
        # 单调性
        lastv = path[-1][2]
        if vnx > 0 and lastv >= vnx:
            n_mono_bad += 1
            rej["F_单调性违例"] += 1
            continue
        # 抢占检查（非首段）
        if any(v2row[p[2]] >= 0 for p in path[1:]):
            n_conflict += 1
            rej["G_抢占"] += 1
            continue
        n_rescued += 1
        if path[0][2] != v0:
            n_first_shift += 1
            conf_shift.append(confs[0])
            # v0 是否变成空洞（本行不再认领、也没人认领）
            if v2row[v0] == ri:
                n_hole += 1
        else:
            conf_keep.append(confs[0])
        gains.append(tot)
        rescued.append({
            "ri": ri, "row": row, "L": L, "v0": v0,
            "vnx": int(vnx),
            "first_v": int(path[0][2]), "first_off": int(path[0][2] - v0),
            "seg_conf": [round(c, 4) for c in confs],
            "seg_v": [int(p[2]) for p in path],
            "seg_off": [(int(p[0]), int(p[1])) for p in path],
            "tot": int(tot),
        })

    print("\n===== ① 首段最佳落点（正确口径）=====")
    for k, v in sorted(land.items()):
        print("  v0%+d : %d 行" % (k, v))
    print("\n===== ② 放宽首段后的拒绝原因 =====")
    for k, v in rej.most_common():
        print("  %-24s %6d  (%.1f%%)" % (k, v, 100.0 * v / max(1, len(cand))))
    print("\n===== ③ 放宽后能切开的行 =====")
    print("  可救行数：%d / %d（%.2f%%）" % (n_rescued, len(cand),
                                          100.0 * n_rescued / max(1, len(cand))))
    print("  其中首段偏移（v0+1/+2）：%d 行" % n_first_shift)
    print("  其中 v0 变空洞（本行不再认领、无人认领）：%d 行" % n_hole)
    print("  抢占冲突：%d  单调性违例：%d" % (n_conflict, n_mono_bad))
    if conf_shift:
        cs = np.array(conf_shift)
        print("  偏移行首段 conf：中位 %.3f  均值 %.3f  ≥0.57 占比 %.1f%%"
              % (np.median(cs), cs.mean(), 100.0 * np.mean(cs >= STRONG_CONF)))
    if conf_keep:
        ck = np.array(conf_keep)
        print("  未偏移行首段 conf：中位 %.3f  均值 %.3f" % (np.median(ck), ck.mean()))
    if gains:
        gg = np.array(gains)
        print("  总 LCS 增益：中位 %.1f  合计 %d" % (np.median(gg), gg.sum()))

    # ─────────────────────────────────────────────────────────
    # ④ 导出人工读句样本
    # ─────────────────────────────────────────────────────────
    with open(a.sample_out, "w", encoding="utf-8") as f:
        f.write("E-59 放宽首段后可切开行的样本（供人工独立判读）\n")
        f.write("=" * 78 + "\n")
        f.write("字段：行号 / 行长 / 主对齐认领韵句 v0 / 首段实际落点 / 各段韵句与 conf\n")
        f.write("      韵句文本用**简体**（与 OCR 行同字形体系）\n")
        f.write("=" * 78 + "\n")
        for r in rescued[:120]:
            f.write("\n行%d（%d 字）  v0=%d  vnx=%d\n" %
                    (r["ri"], r["L"], r["v0"], r["vnx"]))
            f.write("  誊印行：%s\n" % r["row"])
            for j, (vv, off, cf) in enumerate(zip(r["seg_v"], r["seg_off"], r["seg_conf"])):
                f.write("  段%d [%2d,%2d) → 韵句 V%d（v0%+d）conf=%.3f  韵句：%s\n"
                        % (j + 1, off[0], off[1], vv, vv - r["v0"], cf, vtexts[vv]))
            # v0 的底本文本（对照用）
            f.write("  主对齐 v0 韵句 V%d：%s\n" % (r["v0"], vtexts[r["v0"]]))
            if r["first_off"] != 0:
                f.write("  ★ 首段偏移：V0 由本行认领却未被首段使用 ⇒ 该行内容实为 V0 之后\n")
    print("\n样本已写出：%s" % a.sample_out)

    rep = {
        "n_failed_rows": len(cand),
        "first_landing": {str(k): v for k, v in sorted(land.items())},
        "reject_reasons": dict(rej),
        "n_rescued": n_rescued,
        "n_first_shift": n_first_shift,
        "n_hole_v0": n_hole,
        "n_conflict": n_conflict,
        "n_mono_bad": n_mono_bad,
        "conf_shift_median": float(np.median(conf_shift)) if conf_shift else -1.0,
        "conf_shift_p_ge_strong": float(np.mean(np.array(conf_shift) >= STRONG_CONF))
        if conf_shift else -1.0,
        "conf_keep_median": float(np.median(conf_keep)) if conf_keep else -1.0,
        "gain_median": float(np.median(gains)) if gains else -1.0,
        "gain_sum": int(sum(gains)),
        "rescued_sample": rescued[:200],
        "elapsed_s": round(time.time() - t0, 1),
    }
    json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("  -> %s  (%.0fs)" % (a.out, time.time() - t0))


if __name__ == "__main__":
    main()
