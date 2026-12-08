# -*- coding: utf-8 -*-
"""**长行切分补救器**（E-59 结论的生产落地）——只处理「生产切分器切不开」的长行。

问题
----
生产切分器 `lhm_split_longrows.py` 对已认领长行 37,190 行切开了 27,236 行，
其余 9,954 行失败。失败主因（E-59/E-59b 实测，**纠正了旧诊断的口径错误**）：

  ★ **不是「DP 首段分配错」**。
    旧诊断 `diag_lhm_split_fail.py` 算「最佳段 conf」时对韵句 v0 也做了
    `if v2row[v] >= 0: continue`，而 `v2row[v0] == ri`（**本行自己认领 v0**）
    ⇒ v0 永远被排除 ⇒ 「无任何可用段 92.3%」是**伪统计**。

  ★ 真实机制：**首联 OCR 讹字多 ⇒ 首段 conf 落在 0.29~0.43 < MIN_SEG_CONF=0.50
    ⇒ 整行被拒**，连带第 2/3 联的异文证据全部丢失。
    独立判据（E-59b「上一已匹配行尾字 vs v0」交叉验证）：
      「首联在本行」5,409 行（54.3%）／「首联可能在上一行尾」**仅 2 行（0.0%）**
      ⇒ **主对齐的锚点 v0 是对的，不该动**。

做法（方案 γ）
--------------
  保持生产切分器**一行不改**（既有 27,236 行结果逐条不动），
  本脚本只对「切分失败的长行」跑一遍**放宽首段 conf 闸**的 DP：
    * 首段目标韵句**仍锁定 v0**（锚点不动）；
    * 首段 conf 闸单独下调到 `--first-conf`（默认 0.30）；
    * 其余段仍 ≥ MIN_SEG_CONF=0.50；
    * ★ **段间韵句必须相邻（gap=1）**：跳过韵句的切分会把中间那联的讹字
      算进下一联 ⇒ 制造假异文（E-59c 实测：γ 全量 1,680 行里有 165 行 gap=2
      ⇒ 本脚本**排除**这类路径，只取 gap 全 =1 的 1,515 行）；
    * 整体 LCS 增益 > 0；不得抢占主对齐表或既有切分表已认领的韵句；
    * 单调性：末段韵句 < 下一已匹配行认领的韵句。

产物
----
`work/lhm_align_page/split_map_g30.npz` = **既有切分表 + 本次补救段**（合并表）
（另出 `--out-new` 只含补救段的表，便于 A/B）

用法（环境 A）：
  D:/Python/Python314/python.exe lhm_split_rescue.py --first-conf 0.30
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
                                MAX_SEG, MIN_GAIN, lcs_bits)

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
WORK = os.path.join(BASE, "work")
ALIGN_DIR = os.path.join(WORK, "lhm_align_page")
HAN = re.compile(r"[\u4e00-\u9fff]")


def split_rescue(row, vtexts, v0, hi, claimed, v2row, n_v, first_conf):
    """只允许「首段 = v0 + 段间相邻」的切分。

    claimed: 韵句 → 占用行号（**既有切分表**已认领的韵句）
    v2row  : 主对齐表的韵句 → 行号（已认领韵句不可抢占）
    返回 (path, tot, confs) 或 (None, 0, [])
    """
    L = len(row)
    cache = {}

    def lcs_seg(i, sl, vv):
        key = (i, sl, vv)
        r = cache.get(key)
        if r is None:
            r = lcs_bits(row[i:i + sl], vtexts[vv])
            cache[key] = r
        return r

    dpt = {}
    for sl in range(SEG_MIN, min(L, SEG_MAX) + 1):
        sc = lcs_seg(0, sl, v0)
        if sc < 1:
            continue
        dpt[(sl, 0)] = (sc, [(0, sl, v0, sc)])

    max_seg = min(MAX_SEG, max(1, L // 6))
    for j in range(1, max_seg + 1):
        for i in range(1, L + 1):
            prev = dpt.get((i, j - 1))
            if prev is None:
                continue
            lastv = prev[1][-1][2]
            # ★ **段间必须相邻**（gap = 1）：不跳韵句
            if lastv + 1 > hi or lastv + 1 >= n_v:
                continue
            vv = lastv + 1
            # 不得抢占：主对齐表已认领的韵句 / 既有切分表已认领的韵句
            if v2row[vv] >= 0 or vv in claimed:
                continue
            for sl in range(SEG_MIN, min(L - i, SEG_MAX) + 1):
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
        if j < 1 or L - i > MIN_TAIL:
            continue
        ok = True
        confs = []
        for si, (s0, s1, vv, sc) in enumerate(path):
            den = float(min(s1 - s0, len(vtexts[vv])))
            cf = sc / max(1.0, den)
            thr = first_conf if si == 0 else MIN_SEG_CONF
            if cf < thr:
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
        return None, 0, []
    tot, path, confs = best
    if len(path) <= 1:
        return None, 0, []
    # 增益：相对「只取首段（任意长度）」的最优 LCS
    best1 = 0
    for sl in range(SEG_MIN, min(L, SEG_MAX) + 1):
        sc = lcs_seg(0, sl, v0)
        if sc > best1:
            best1 = sc
    if tot - best1 < MIN_GAIN:
        return None, 0, []
    return path, tot, confs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(WORK, "lhm_teng_base3.json"))
    ap.add_argument("--align", default=os.path.join(ALIGN_DIR, "line_map12mr.npz"))
    ap.add_argument("--split", default=os.path.join(ALIGN_DIR, "split_map.npz"))
    ap.add_argument("--out", default=os.path.join(ALIGN_DIR, "split_map_g30.npz"))
    ap.add_argument("--out-new", default=os.path.join(ALIGN_DIR, "split_map_rescue.npz"))
    ap.add_argument("--report", default=os.path.join(BASE, "logs", "lhm_split_rescue.json"))
    ap.add_argument("--first-conf", type=float, default=0.30,
                    help="首段（锚定 v0）的 conf 闸；其余段仍 ≥ %.2f" % MIN_SEG_CONF)
    a = ap.parse_args()

    t0 = time.time()
    verses = load_v98_verses(verbose=False)
    vtexts = [v[1] for v in verses]
    n_v = len(vtexts)
    print("1998 韵句 %d (%.0fs)" % (n_v, time.time() - t0), flush=True)

    d = json.load(open(a.base, encoding="utf-8"))
    rows = load_rows(d["pages"])
    t2s = opencc.OpenCC("t2s")
    rhan = ["".join(HAN.findall(t2s.convert(r[0]))) for r in rows]
    M = len(rhan)

    z = np.load(a.align, allow_pickle=True)
    row2v = z["row2v"]
    v2row = z["v2row"]

    sp = np.load(a.split, allow_pickle=True)
    old_ri = sp["spl_ri"].astype(np.int64)
    old_off = sp["spl_off"].astype(np.int64)
    old_v = sp["spl_v"].astype(np.int64)
    old_lcs = sp["spl_lcs"].astype(np.int64)
    old_conf = sp["spl_conf"].astype(np.float64)
    split_rows = set(np.unique(old_ri).tolist())
    print("既有切分表：%d 行 / %d 段（%.0fs）" % (len(split_rows), len(old_ri), time.time() - t0),
          flush=True)

    # 已被既有切分表认领的韵句（不可抢占）
    claimed = {}
    for k in range(len(old_ri)):
        vv = int(old_v[k])
        if vv not in claimed:
            claimed[vv] = int(old_ri[k])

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
    print("待补救的长行：%d" % len(cand), flush=True)

    new_ri, new_off, new_v, new_lcs, new_conf = [], [], [], [], []
    n_seg_hist = collections.Counter()
    first_confs = []
    n_mono_bad = 0
    n_conflict = 0
    n_no_path = 0

    for k, ri in enumerate(cand):
        if k % 2000 == 0:
            print("  %d/%d (%.0fs)" % (k, len(cand), time.time() - t0), flush=True)
        row = rhan[ri]
        v0 = int(row2v[ri])
        vnx = int(nxt_v[ri])
        hi = vnx - 1 if vnx > v0 else min(n_v - 1, v0 + 3)
        if hi <= v0:
            n_no_path += 1
            continue
        path, tot, confs = split_rescue(row, vtexts, v0, hi, claimed, v2row,
                                        n_v, a.first_conf)
        if not path:
            n_no_path += 1
            continue
        # 单调性
        if vnx > 0 and path[-1][2] >= vnx:
            n_mono_bad += 1
            continue
        # 抢占检查（主对齐表 + 既有切分表）
        if any(v2row[p[2]] >= 0 for p in path[1:]):
            n_conflict += 1
            continue
        if any(p[2] in claimed for p in path[1:]):
            n_conflict += 1
            continue
        # 段间相邻性复核
        if any(path[j][2] - path[j - 1][2] != 1 for j in range(1, len(path))):
            n_conflict += 1
            continue
        for (s0, s1, vv, sc) in path:
            new_ri.append(ri)
            new_off.append((s0, s1))
            new_v.append(vv)
            new_lcs.append(sc)
            den = float(min(s1 - s0, len(vtexts[vv])))
            cf = sc / max(1.0, den)
            new_conf.append(cf)
            if vv not in claimed:
                claimed[vv] = ri
        n_seg_hist[len(path)] += 1
        first_confs.append(confs[0])

    n_rows_new = sum(n_seg_hist.values())
    print("\n===== 补救结果 =====")
    print("补救行数：%d / %d（%.2f%%）  新增认领韵句：%d"
          % (n_rows_new, len(cand), 100.0 * n_rows_new / max(1, len(cand)),
             len(new_v) - n_rows_new))
    print("段数分布：%s" % dict(sorted(n_seg_hist.items())))
    if first_confs:
        fc = np.array(first_confs)
        print("首段 conf：中位 %.3f 均值 %.3f  ≥0.40 占比 %.1f%%"
              % (np.median(fc), fc.mean(), 100.0 * np.mean(fc >= 0.40)))
    allc = np.array(new_conf) if new_conf else np.array([])
    if len(allc):
        print("全部段 conf：中位 %.3f  过0.60闸 %.1f%%  过0.85闸 %.1f%%"
              % (np.median(allc), 100.0 * np.mean(allc >= 0.60), 100.0 * np.mean(allc >= 0.85)))
    print("单调性违例丢弃：%d  抢占丢弃：%d  无出路：%d" % (n_mono_bad, n_conflict, n_no_path))

    # ---- 写「仅补救段」表 ----
    np.savez_compressed(
        a.out_new,
        spl_ri=np.array(new_ri, dtype=np.int32),
        spl_off=np.array(new_off, dtype=np.int16),
        spl_v=np.array(new_v, dtype=np.int32),
        spl_lcs=np.array(new_lcs, dtype=np.int16),
        spl_conf=np.array(new_conf, dtype=np.float32),
    )
    # ---- 写「既有 + 补救」合并表（生产用）----
    np.savez_compressed(
        a.out,
        spl_ri=np.concatenate([old_ri, np.array(new_ri, dtype=np.int32)]),
        spl_off=np.concatenate([old_off, np.array(new_off, dtype=np.int16)]),
        spl_v=np.concatenate([old_v, np.array(new_v, dtype=np.int32)]),
        spl_lcs=np.concatenate([old_lcs, np.array(new_lcs, dtype=np.int16)]),
        spl_conf=np.concatenate([old_conf, np.array(new_conf, dtype=np.float32)]),
    )
    print("  -> %s（合并表）" % a.out)
    print("  -> %s（仅补救段）" % a.out_new)

    json.dump({
        "first_conf": a.first_conf,
        "rows_failed_before": len(cand),
        "rows_rescued": n_rows_new,
        "new_verses": len(new_v) - n_rows_new,
        "seg_hist": dict(n_seg_hist),
        "first_conf_median": float(np.median(first_confs)) if first_confs else -1.0,
        "conf_median": float(np.median(allc)) if len(allc) else -1.0,
        "mono_bad": n_mono_bad,
        "conflict": n_conflict,
        "no_path": n_no_path,
        "old_rows": len(split_rows),
        "old_total_verses": len(old_v),
        "elapsed_s": round(time.time() - t0, 1),
    }, open(a.report, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("  -> %s  (%.0fs)" % (a.report, time.time() - t0))


if __name__ == "__main__":
    main()
