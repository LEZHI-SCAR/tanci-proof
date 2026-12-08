# -*- coding: utf-8 -*-
"""**长行（串列）切分器** —— 把「一行挤两个韵句」还原成多段，恢复第 2/3 韵句的异文。

问题
----
`build_codes` 用 `list(s)[:7]` 把誊印行截到 7 字（韵句长度），
所以 11~22 字的长行只有**前 7 字**进了比较，后面的韵句内容从未参与比对。
后果（实测）：长行 conf 中位 **0.571**（短行 0.750）、过 0.60 闸 **48.0%**（短行 77.8%），
且第 2、3 个韵句的异文**全部丢失**。

为什么不能固定切 p=7
---------------------
实测 4,000 个长行的最优切点相对 p=7 的偏移：−4..+11，其中 p=7 只占 **26%**。
底稿行**没有几何坐标**（只有文本），所以切点必须**由内容反推**。

方案：行内多段 DP
----------------
对每个已匹配长行 ri（认领韵句 v0）：
  * 段 1 必须对应 v0（行已认领的韵句）；
  * 后续段的目标韵句在 **(v0, v_next) 开区间**内自由选择、严格递增
    —— v_next = 下一个已匹配行认领的韵句，即「长行最多能吞到这里」；
  * 段长 3..12 字（韵句 7 字，容忍 OCR 缺字/多字）；
  * 目标函数：最大化各段 LCS 长度之和。

实测依据（`diag_lhm_split_sem.py`，2,500 长行）：
  * 区间覆盖正确 1965/1965 = **100%**；
  * 切出的韵句被他人认领 **0/2214 = 0%** ⇒ 纯增益，不制造冲突；
  * 破坏单调性 **0 处**。

产物
----
`work/lhm_align_page/split_map.npz`（**独立副表，不改主对齐表**）：
  spl_ri   长行行号
  spl_off  每段在行内的 (起, 止)
  spl_v    每段对应的韵句号
  spl_lcs  每段的 LCS 长度
  spl_conf 每段的归一化相似度

下游 `lhm_make_product6.py` 用它做**段级**字符对齐。

跑法（环境 A）：
  D:/Python/Python314/python.exe lhm_split_longrows.py
"""
import os
import sys
import json
import time
import argparse
import collections

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_dp import load_rows
from lhm_align_line import load_v98_verses
from lhm_align_row7 import T2S

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")

# 参数
SEG_MIN = 3          # 段长下界
SEG_MAX = 12         # 段长上界
MIN_SEG_CONF = 0.50  # 每段的归一化 LCS 门槛
MIN_TAIL = 4         # 行尾允许未覆盖的字数上限（超出则整行未切干净）
MAX_SEG = 3          # 最多切几段
MAX_GAP = 2          # 相邻两段韵句号的最大间隔（实测只有 1 与 2 出现过）
MIN_GAIN = 1         # 切分相对「只取段 1」的最小增益（LCS 长度）


def lcs_bits(a, b):
    """位并行 LCS 长度（Python 大整数版，短串足够快）。"""
    m = len(b)
    if m == 0 or not a:
        return 0
    PM = {}
    for i, ch in enumerate(b):
        PM[ch] = PM.get(ch, 0) | (1 << i)
    mask = (1 << m) - 1
    V = mask
    for ch in a:
        U = V & PM.get(ch, 0)
        V = ((V + U) | (V - U)) & mask
    return m - bin(V).count("1")


def split_one(row, vtexts, v0, hi, v2row, n_v, cache):
    """对一个长行做多段 DP，返回 (path, score) 或 (None, 0)。

    path: [(start, end, verse, lcs, conf)]
    """
    L = len(row)

    def lcs_seg(i, sl, vv):
        key = (i, sl, vv)
        r = cache.get(key)
        if r is None:
            seg = row[i:i + sl]
            r = lcs_bits(seg, vtexts[vv])
            cache[key] = r
        return r

    # ---- DP：dpt[(i, j)] = (总分, path) ----
    dpt = {}
    for sl in range(SEG_MIN, min(L, SEG_MAX) + 1):
        sc = lcs_seg(0, sl, v0)
        dpt[(sl, 0)] = (sc, [(0, sl, v0, sc)])

    max_seg = min(MAX_SEG, max(1, L // 6))
    for j in range(1, max_seg + 1):
        for i in range(1, L + 1):
            prev = dpt.get((i, j - 1))
            if prev is None:
                continue
            lastv = prev[1][-1][2]
            # ★ 韵句间隔上限 MAX_GAP：
            #   实测间隔只有 1（连续）与 2（跳一格）出现过；
            #   若不设限，DP 会把「在书轩」这种 3 字残段配到 17 格外的韵句上
            #   （实测 行33215：V38442 → V38459）—— 那是**切分错位**，
            #   因为两段合并起来恰好就是 V38442 的全文。
            gap_hi = min(hi, lastv + MAX_GAP)
            for sl in range(SEG_MIN, min(L - i, SEG_MAX) + 1):
                for vv in range(lastv + 1, gap_hi + 1):
                    if vv >= n_v:
                        break
                    # 已被别的行认领的韵句不能抢（否则两个行认领同一韵句）
                    if v2row[vv] >= 0:
                        continue
                    sc = lcs_seg(i, sl, vv)
                    if sc < 2:
                        continue
                    tot = prev[0] + sc
                    key = (i + sl, j)
                    cur = dpt.get(key)
                    # ★ 同分时**段数少者优先**：
                    #   少切一段永远不会更差（合并两段至少不损失总分），
                    #   而多切会把边界切碎、给错位打开缺口。
                    if cur is None or tot > cur[0] or (tot == cur[0] and
                                                      len(prev[1]) + 1 < len(cur[1])):
                        dpt[key] = (tot, prev[1] + [(i, i + sl, vv, sc)])

    # ---- 收集候选：每段归一化 LCS ≥ 门槛，且尾部余字 ≤ MIN_TAIL ----
    #    同分时优先：段数少 → 尾部余字少
    best = None
    for (i, j), (tot, path) in dpt.items():
        if j < 1:
            continue
        if L - i > MIN_TAIL:
            continue
        ok = True
        confs = []
        for (s0, s1, vv, sc) in path:
            seg_len = s1 - s0
            den = float(min(seg_len, len(vtexts[vv])))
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
        # 同分时段数少者优先；再同则尾部余字少者优先
        if (tot > bt or
                (tot == bt and len(path) < len(bp)) or
                (tot == bt and len(path) == len(bp) and (L - i) < (L - bp[-1][1]))):
            best = (tot, path, confs)

    if best is None:
        return None, 0, []
    tot, path, confs = best

    # ---- 只切「一段」没有意义（那是原状），至少 2 段 ----
    if len(path) <= 1:
        return None, 0, []

    # ---- 增益判据：切分后的总增益必须为正 ----
    #   「只取段 1」的最优得分（允许段 1 切点比方案里的更晚）作基线
    best1 = 0
    for sl in range(SEG_MIN, min(L, SEG_MAX) + 1):
        sc = lcs_seg(0, sl, v0)
        if sc > best1:
            best1 = sc
    gain = tot - best1
    if gain < MIN_GAIN:
        return None, 0, []

    return path, tot, confs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base3.json"))
    ap.add_argument("--align", default=os.path.join(OUTDIR, "line_map12mr.npz"))
    ap.add_argument("--out", default=os.path.join(OUTDIR, "split_map.npz"))
    ap.add_argument("--report", default=os.path.join(BASE, "logs", "lhm_split_report.json"))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    t0 = time.time()
    verses = load_v98_verses(verbose=False)
    vtexts = [T2S.convert(v[1]) for v in verses]
    n_v = len(vtexts)
    print("1998 韵句 %d (%.0fs)" % (n_v, time.time() - t0), flush=True)

    d = json.load(open(a.base, encoding="utf-8"))
    rows = load_rows(d["pages"])
    rtexts = [T2S.convert(r[0]) for r in rows]
    M = len(rtexts)
    print("底稿行 %d (%.0fs)" % (M, time.time() - t0), flush=True)

    z = np.load(a.align)
    row2v = z["row2v"]
    v2row = z["v2row"]

    # 下一个已匹配行认领的韵句
    nxt_v = np.full(M, -1, dtype=np.int64)
    last = -1
    for ri in range(M - 1, -1, -1):
        nxt_v[ri] = last
        v = int(row2v[ri])
        if v >= 0:
            last = v

    long_rows = [ri for ri in range(M) if len(rtexts[ri]) > 7 and row2v[ri] >= 0]
    if a.limit:
        long_rows = long_rows[:a.limit]
    print("长行（已匹配）%d" % len(long_rows), flush=True)

    spl_ri = []
    spl_off = []
    spl_v = []
    spl_lcs = []
    spl_conf = []
    n_seg = collections.Counter()
    conf_all = []
    gap_all = collections.Counter()
    n_conflict = 0
    n_mono_bad = 0

    for k, ri in enumerate(long_rows):
        if k % 5000 == 0:
            print("  %d/%d (%.0fs)" % (k, len(long_rows), time.time() - t0), flush=True)
        row = rtexts[ri]
        v0 = int(row2v[ri])
        vnx = int(nxt_v[ri])
        hi = vnx - 1 if vnx > v0 else min(n_v - 1, v0 + 3)
        if hi <= v0:
            continue
        cache = {}
        path, tot, confs = split_one(row, vtexts, v0, hi, v2row, n_v, cache)
        if not path:
            continue
        # 段 1 必须认领 v0；若段 1 韵句被抢则丢弃
        if path[0][2] != v0:
            continue
        # 单调性：最后一段的韵句必须 < 下一行认领的韵句
        lastv = path[-1][2]
        if vnx > 0 and lastv >= vnx:
            n_mono_bad += 1
            continue
        # 抢占检查
        if any(v2row[p[2]] >= 0 for p in path[1:]):
            n_conflict += 1
            continue
        for (s0, s1, vv, sc) in path:
            spl_ri.append(ri)
            spl_off.append((s0, s1))
            spl_v.append(vv)
            spl_lcs.append(sc)
            den = float(min(s1 - s0, len(vtexts[vv])))
            spl_conf.append(sc / max(1.0, den))
            conf_all.append(sc / max(1.0, den))
        n_seg[len(path)] += 1
        for j in range(1, len(path)):
            gap_all[path[j][2] - path[j - 1][2]] += 1

    ca = np.array(conf_all)
    n_rows_split = sum(n_seg.values())
    print("\n===== 切分结果 =====")
    print("切分行数：%d / %d（%.1f%%）" % (n_rows_split, len(long_rows),
                                       100.0 * n_rows_split / max(1, len(long_rows))))
    print("段数分布：%s" % dict(sorted(n_seg.items())))
    print("新增认领韵句：%d 条" % (len(spl_v) - n_rows_split))
    if len(ca):
        print("每段归一化 LCS：中位 %.3f 均值 %.3f 过0.60闸 %.1f%% 过0.80闸 %.1f%%"
              % (float(np.median(ca)), float(ca.mean()),
                 100.0 * float(np.mean(ca >= 0.60)), 100.0 * float(np.mean(ca >= 0.80))))
    print("韵句间隔分布：%s" % dict(sorted(gap_all.items())))
    print("抢占冲突丢弃：%d 行；单调性违例丢弃：%d 行" % (n_conflict, n_mono_bad))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(
        a.out,
        spl_ri=np.array(spl_ri, dtype=np.int32),
        spl_off=np.array(spl_off, dtype=np.int16),
        spl_v=np.array(spl_v, dtype=np.int32),
        spl_lcs=np.array(spl_lcs, dtype=np.int16),
        spl_conf=np.array(spl_conf, dtype=np.float32),
    )
    json.dump({"rows_total": len(long_rows),
               "rows_split": n_rows_split,
               "seg_hist": dict(n_seg),
               "new_verses": len(spl_v) - n_rows_split,
               "conf_median": float(np.median(ca)) if len(ca) else -1.0,
               "conf_p60": float(np.mean(ca >= 0.60)) if len(ca) else -1.0,
               "conf_p80": float(np.mean(ca >= 0.80)) if len(ca) else -1.0,
               "gap_hist": dict(gap_all),
               "conflicts": n_conflict,
               "mono_bad": n_mono_bad,
               "elapsed_s": round(time.time() - t0, 1)},
              open(a.report, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("  -> %s  (%.0fs)" % (a.out, time.time() - t0))


if __name__ == "__main__":
    main()
