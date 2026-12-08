# -*- coding: utf-8 -*-
"""**未对齐行认领**：为 `v<0` 的誊印行在邻域内寻找正确的 1998 韵句（E-4i）

════════════════════════════════════════════════════════════════════
为什么需要这个脚本
════════════════════════════════════════════════════════════════════
诊断（`probe_e20` ~ `probe_e26`，全链实测）：

  · 誊印本 v3 机械校对版全书 563,186 列里，**10,377 列（1.84%）拿不到 `ri`**，
    但这**全是正常过滤**（附册页 4,257 + 汉字<3 短行 6,120）⇒ **不是对齐表的锅**；
  · **32,739 列（5.81%）有 `ri` 但 `row2v[ri] < 0`**（未对齐）⇒ **这才是主因**；
    · 其中 1,014 行在卷一的**「序」区**（1998 底本没有《序》⇒ **物理不可对齐**）；
    · 其余 **31,724 行**散布全书 ⇒ 真正的算法损失。
  · `lhm_align_reloc.py`（局部重定位）**只处理「已对齐但置信度低」的行**
    （`lhm_align_reloc.py:154-155` 显式 `if v < 0: continue`）
    ⇒ **完全跳过了未对齐行** ⇒ 这是**设计盲区**。
  · 局部最佳 LCS 相似度分析（`probe_e24`，抽样 800 条）：
    · 最佳 sim ≈ 1.0（**完美匹配却被跳过**）：**5.8%**
    · 其中 **95.2% 的目标韵句从未被任何行占用**（`probe_e25`）
      ⇒ **不是抢占，是 DP 路径没走到**（`probe_e26`：92%）
    · 目标量级：**约 2,189 行**（全书非序 v<0 行 31,724 × 6.6%）
  · 1998 侧**富余 165,027 条韵句**未被占用（24%）⇒ **不是候选不够**。

⇒ 机制：**`dp_align` 是全局单路径 DP**（`lhm_align_dp.py:159-214`）
  —— 某处抢占了韵句 v，后面的行就再也走不到 v
  ⇒ **完美匹配的行被前面的行挤掉**，只能靠**事后认领**救回。

本脚本做什么
════════════════════════════════════════════════════════════════════
对每条 `v<0` 的行：
  1. 在**左右邻居已对齐韵句号**限定的窗口内搜索（不越界，保证可保单调）；
  2. 用 **LCS 相似度**（与 DP 初次拟合同口径 ★ 判据一致性铁律）
     对窗口内候选韵句打分；
  3. 只认领**未被任何行占用**（`v2row[v] < 0`）且分数达标的候选；
  4. 认领后**复核全局单调性**（含册 77 倒序册反向检查）。

★ 判据一致性铁律：refit 的判据必须与初次拟合同口径
  —— 本脚本用 **LCS**，与 `dp_align` 内部用的 `S` 矩阵同源（见 `lhm_sim2.lcs_pairs`）。

输出：`line_map12mrc.npz`（新增数组 `claimed`）与报告 JSON。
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
from lhm_align_dp import load_rows
from lhm_align_line import load_v98_verses
from lhm_align_row7 import T2S, build_codes
from lhm_sim2 import sim_block_lcs

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")
HAN = re.compile(r"[\u3400-\u9fff]")


def build_pos_maps(texts):
    """把文本转成「每字一个位置」的扁平数组 + 长度，供位并行 LCS 用。"""
    pos = np.full(len(texts), -1, dtype=np.int64)
    lens = np.zeros(len(texts), dtype=np.int32)
    flat = []
    off = 0
    for i, t in enumerate(texts):
        n = len(t)
        pos[i] = off
        lens[i] = n
        off += n
    return pos, lens, off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base3.json"))
    ap.add_argument("--align", default=os.path.join(OUTDIR, "line_map12m.npz"))
    ap.add_argument("--out", default=os.path.join(OUTDIR, "line_map12mrc.npz"))
    ap.add_argument("--report", default=os.path.join(BASE, "logs", "lhm_claim_report.json"))
    ap.add_argument("--min-score", type=float, default=0.85,
                    help="认领的绝对相似度下限（LCS 口径）")
    ap.add_argument("--win", type=int, default=40,
                    help="在左右邻居韵句号之外额外搜索的韵句条数")
    ap.add_argument("--max-rows", type=int, default=0,
                    help="只处理前 N 条未对齐行（调试用；0=全部）")
    ap.add_argument("--reverse-vols", default="77",
                    help="**册内倒序**的册号（逗号分隔）")
    ap.add_argument("--batch", type=int, default=4000, help="LCS 批大小")
    ap.add_argument("--debug", action="store_true", help="打印最佳分数诊断")
    ap.add_argument("--sample", type=int, default=0,
                    help="只随机抽 N 条未对齐行处理（0=全部；调试用）")
    a = ap.parse_args()

    t0 = time.time()
    d = json.load(open(a.base, encoding="utf-8"))
    pages = d["pages"]
    rows = load_rows(pages)
    rtexts = ["".join(HAN.findall(T2S.convert(r[0]))) for r in rows]

    z = np.load(a.align)
    row2v = z["row2v"].copy()
    v2row = z["v2row"].copy()
    vconf = z["vconf"].copy() if "vconf" in z.files else np.full(len(row2v), -1.0, np.float32)
    rowmeta = z["rowmeta"]
    M = min(len(rows), len(row2v))

    verses = load_v98_verses(verbose=True)
    vtexts = ["".join(HAN.findall(T2S.convert(v[1]))) for v in verses]
    n_v = len(vtexts)
    print("  誊印行 %d   1998 韵句 %d" % (M, n_v), flush=True)

    # ---- 字符编码（★ 与 DP 的 S 矩阵**完全同口径**）----
    # DP 用 build_codes(seqs, sentinel) 建 (n,7) 编码 + 长度，
    # 再用 sim_block_lcs(VB, TB, lv, lt, den_mode="min") 算相似度。
    # ★ 判据一致性铁律：认领的判据必须与初次拟合同口径 ⇒ 这里逐字照搬。
    vtexts_raw = [T2S.convert(v[1]) for v in verses]
    rtexts_raw = [T2S.convert(r[0]) for r in rows[:M]]
    VB, VL, vmap = build_codes(vtexts_raw, -1)
    RB, RL, _ = build_codes(rtexts_raw, -1, mp=vmap)
    n_codes = len(vmap)

    # ---- 倒序册 ----
    rev_vols = set()
    for s in a.reverse_vols.split(","):
        s = s.strip()
        if s:
            rev_vols.add(int(s))
    vol_of_row = np.full(M, -1, dtype=np.int64)
    for ri in range(M):
        pi = int(rowmeta[ri][0])
        if pi < len(pages):
            f = pages[pi].get("f", "")
            m = re.search(r"第([一二三四五六七八九十百零]+)冊", f)
            if m:
                vol_of_row[ri] = _cn2int(m.group(1))
    row_is_rev = np.array([vol_of_row[ri] in rev_vols for ri in range(M)])

    # ---- 收集未对齐行 ----
    unaligned = [ri for ri in range(M) if int(row2v[ri]) < 0]
    if a.sample:
        import random
        random.seed(12345)
        unaligned = random.sample(unaligned, min(a.sample, len(unaligned)))
        unaligned.sort()
    if a.max_rows:
        unaligned = unaligned[:a.max_rows]
    print("  未对齐行：%d" % len(unaligned), flush=True)

    # ---- 逐行搜索 ----
    # 预先算好每行的左右邻居韵句号界
    prev_v = np.full(M, -1, dtype=np.int64)
    next_v = np.full(M, n_v, dtype=np.int64)
    last = -1
    for ri in range(M):
        prev_v[ri] = last
        if int(row2v[ri]) >= 0:
            last = int(row2v[ri])
    last = n_v
    for ri in range(M - 1, -1, -1):
        next_v[ri] = last
        if int(row2v[ri]) >= 0:
            last = int(row2v[ri])

    n_claim = 0
    n_low = 0
    n_occupied = 0
    hist = collections.Counter()
    claimed_rows = []
    dbg_best = []
    dbg_win = []
    t_claim = 0.0

    for b0 in range(0, len(unaligned), a.batch):
        chunk = unaligned[b0:b0 + a.batch]

        for t, ri in enumerate(chunk):
            # ★ 窗口**实时计算**（不能用批内预先算好的）——
            #   因为前面的行可能刚刚被认领，界已经变了。
            lo = max(0, int(prev_v[ri]) + 1)
            hi = min(n_v, int(next_v[ri]))
            lo2 = max(0, lo - a.win)
            hi2 = min(n_v, hi + a.win)
            if hi2 <= lo2:
                hi2 = min(n_v, lo2 + 1)
            if hi2 <= lo2:
                continue
            vs = np.arange(lo2, hi2, dtype=np.int64)
            # ★ 与 DP 同口径：sim_block_lcs(行, 韵句, 行长, 韵句长, den_mode="min")
            #   返回 (行, 韵句) ⇒ 1 行时取 **[0]**（不是 [:, 0]，
            #   后者取的是「第一个韵句」这一个标量 ⇒ 整批分数全 0）
            sc = sim_block_lcs(RB[ri:ri + 1], VB[vs],
                               RL[ri:ri + 1], VL[vs],
                               den_mode="min", W=0, n_codes=n_codes)[0]
            k = int(sc.argmax())
            best_s = float(sc[k])
            best_v = int(vs[k])
            if a.debug:
                dbg_best.append(best_s)
                dbg_win.append((ri, lo2, hi2, int(prev_v[ri]), int(next_v[ri]),
                                best_v))
            if best_s < a.min_score:
                n_low += 1
                continue
            if int(v2row[best_v]) >= 0:
                n_occupied += 1
                continue
            # 单调性复核
            if row_is_rev[ri]:
                ok = (int(prev_v[ri]) < 0 or best_v < int(prev_v[ri])) and \
                     (best_v > int(next_v[ri]))
            else:
                ok = best_v > int(prev_v[ri]) and best_v < int(next_v[ri])
            if not ok:
                n_low += 1
                continue
            row2v[ri] = best_v
            v2row[best_v] = ri
            vconf[ri] = best_s
            n_claim += 1
            hist[best_s // 0.05 * 0.05] += 1
            claimed_rows.append((ri, best_v, best_s))
            # ★★ 认领成功后**立即更新邻居界** ——
            #   否则相邻的未对齐行仍用「认领前」的旧界，
            #   会各自认领到对方的韵句 ⇒ **产生单调性违例**
            #   （实测：旧写法在 3,642 次认领后留下 17 处违例，
            #    典型如 ri 242381..242399 整串递减）。
            p = ri - 1
            while p >= 0 and int(row2v[p]) < 0:
                prev_v[p] = best_v
                p -= 1
            q = ri + 1
            while q < M and int(row2v[q]) < 0:
                next_v[q] = best_v
                q += 1
        if (b0 // a.batch) % 5 == 0:
            print("    %d/%d  已认领 %d  用时 %.0fs"
                  % (b0 + len(chunk), len(unaligned), n_claim,
                     time.time() - t0), flush=True)

    # ---- 复核 ----
    seq = row2v[row2v >= 0]
    dec = int((np.diff(seq) <= 0).sum())
    # ★ 违例检查要**豁免倒序册**（册77 装帧倒序 ⇒ 行序与韵句序天然相反），
    #   否则会报出 ~1,200 处**假违例**（输入表 line_map12m 自带 1,206 处）。
    #   口径与 `lhm_align_mono11.py --reverse-vols 77` 一致。
    dec_real = 0
    run_prev_v = -1
    run_prev_rev = False
    for ri in range(M):
        v = int(row2v[ri])
        if v < 0:
            continue
        if row_is_rev[ri]:
            # 倒序册：内部要求**递减**
            if run_prev_rev and v >= run_prev_v:
                dec_real += 1
            run_prev_rev = True
        else:
            if (not run_prev_rev) and run_prev_v >= 0 and v <= run_prev_v:
                dec_real += 1
            run_prev_rev = False
        run_prev_v = v
    np.savez_compressed(a.out, row2v=row2v, v2row=v2row, vconf=vconf,
                        rowmeta=rowmeta)
    print()
    print("  ★ 认领结果：成功 %d / 未对齐行 %d" % (n_claim, len(unaligned)))
    print("    分数不足/单调性拒绝：%d" % n_low)
    print("    目标韵句已被占用：%d" % n_occupied)
    print("  命中行 %d / %d（%.2f%%）"
          % (int((row2v >= 0).sum()), M, 100.0 * (row2v >= 0).sum() / M))
    print("  全局单调性违例（豁免倒序册）：%d 处 %s"
          % (dec_real, "✓" if dec_real == 0 else "✗"))
    print("  （参考：未豁免的原始 diff 计数 %d 处，含册77 倒序造成的假违例）" % dec)
    print("  相似度分布：%s" % {("%.2f" % k): v for k, v in sorted(hist.items())})
    if a.debug and dbg_best:
        dbg_best.sort()
        print("  [debug] 最佳分数分布：中位 %.4f  最大 %.4f  ≥0.85: %d/%d"
              % (dbg_best[len(dbg_best) // 2], dbg_best[-1],
                 sum(1 for x in dbg_best if x >= 0.85), len(dbg_best)))
        print("  [debug] 窗口样例：%s" % dbg_win[:8])
    print("  -> %s" % a.out)
    json.dump({"n_unaligned": len(unaligned), "n_claim": n_claim,
               "n_low": n_low, "n_occupied": n_occupied,
               "hit": int((row2v >= 0).sum()), "rows": M,
               "mono_violations": dec_real, "mono_violations_raw": dec,
               "sim_hist": {("%.2f" % k): v for k, v in sorted(hist.items())},
               "min_score": a.min_score, "win": a.win},
              open(a.report, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("用时 %.0fs" % (time.time() - t0))


_CN = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7,
       "八": 8, "九": 9}


def _cn2int(s):
    """中文数字（<= 999）转 int。"""
    s = s.replace("兩", "兩")
    total = 0
    if "百" in s:
        a, b = s.split("百", 1)
        total += (_CN.get(a, 1)) * 100
        s = b
    if "十" in s:
        a, b = s.split("十", 1)
        total += (_CN.get(a, 1)) * 10
        s = b
    if s:
        total += _CN.get(s, 0)
    return total


if __name__ == "__main__":
    main()
