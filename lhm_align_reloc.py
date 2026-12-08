# -*- coding: utf-8 -*-
"""对齐结果**局部重定位**：把 DP 判给邻居的低置信度行拉到正确的韵句。

为什么需要
----------
诊断（对 v9c 探针册 2619 个已对齐行）：
  用**字符集合重合率**（对 OCR 缺字不敏感）检查每个行在 ±2 邻域内
  哪个韵句最像 ——

    偏移  0 : 2027 行（96.3%）   ← 对齐正确
    偏移 +1 :   42 行（ 2.0%）
    偏移 +2 :    3 行（ 0.1%）
    并列    :   32 行（ 1.5%）

  即约 3.7% 的行**差一格**。DP 是全局最优，但在少数几处
  「上一行跳过去、下一行抢回来」的抖动处会出现局部错位。
  这些错位在校记里表现为大量**假异文**（「到堂」→「章詢」之类），
  污染校订质量。

做法
----
对**低置信度**的行（相似度 < 阈值）：
  1. 在当前韵句 ±W 邻域内，算每个候选韵句与该行的**字符集合重合率**
     （用多重集交集 / min(总字数)，对缺字鲁棒）；
  2. 若最优候选的分数**明显高于**当前所选韵句，则改判；
  3. 改判后必须仍满足**全局单调**（行号递增 → 韵句号严格递增），
     否则放弃（保留原判）。

为什么用集合重合率而不是位置对计数
----------------------------------
位置对计数（位置 i 字相同）对「OCR 丢字」极其敏感：
誊印缺了中间 2 字，后面的字全部错位 → 分数被拉到 0.29，
反而让**更早的韵句**看起来更准。集合重合率只看「有没有相同的字」，
对缺字鲁棒，能真正回答「这一行说的是哪一句」。

输出：line_mapN.npz -> line_mapR.npz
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
from lhm_align_row7 import T2S
from lhm_sim2 import lcs_pairs

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")
HAN = re.compile(r"[\u3400-\u9fff]")


def multiset_score(a, b):
    """字符多重集重合率：交集 / min(总字数)。

    对 OCR 缺字鲁棒（缺字不惩罚已对上的字），
    对串列也鲁棒（多出的字不惩罚）。
    """
    if not a or not b:
        return 0.0
    ca = collections.Counter(a)
    cb = collections.Counter(b)
    inter = sum((ca & cb).values())
    return inter / float(min(sum(ca.values()), sum(cb.values())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(BASE, "work", "lhm_teng_base3.json"))
    ap.add_argument("--align", default=os.path.join(OUTDIR, "line_map10.npz"))
    ap.add_argument("--out", default=os.path.join(OUTDIR, "line_map10r.npz"))
    ap.add_argument("--report", default=os.path.join(BASE, "logs", "lhm_reloc_report.json"))
    ap.add_argument("--conf", type=float, default=0.90,
                    help="只重定位相似度低于此值的行")
    ap.add_argument("--win", type=int, default=2, help="邻域半径（韵句）")
    ap.add_argument("--margin", type=float, default=0.08,
                    help="最优候选需比原判高出多少才改判")
    ap.add_argument("--min-score", type=float, default=0.55,
                    help="最优候选的绝对下限，低于此不改判")
    ap.add_argument("--iters", type=int, default=2, help="迭代轮数")
    ap.add_argument("--reverse-vols", default="77",
                    help="**册内倒序**的册号（逗号分隔）。"
                         "这些册的行序与韵句序天然相反，单调性检查要反向。")
    ap.add_argument("--batch", type=int, default=20000, help="LCS 批大小")
    a = ap.parse_args()

    t0 = time.time()
    d = json.load(open(a.base, encoding="utf-8"))
    pages = d["pages"]
    rows = load_rows(pages)
    # ★ 两侧都统一转简体后再比对 —— 否则繁简字形不同，
    #   多重集重合率会被严重低估，导致改判候选为 0。
    rtexts = ["".join(HAN.findall(T2S.convert(r[0]))) for r in rows]

    z = np.load(a.align)
    row2v = z["row2v"].copy()
    v2row = z["v2row"].copy()
    vconf = z["vconf"].copy() if "vconf" in z.files else np.full(len(row2v), -1.0, np.float32)
    rowmeta = z["rowmeta"]
    M = min(len(rows), len(row2v))
    if len(rows) != len(row2v):
        print("  ⚠ 行数不一致：底稿 %d / 对齐表 %d，按 %d 处理"
              % (len(rows), len(row2v), M), flush=True)

    verses = load_v98_verses(verbose=True)
    vtexts = ["".join(HAN.findall(T2S.convert(v[1]))) for v in verses]
    n_v = len(vtexts)
    print("  1998 韵句 %d" % n_v, flush=True)

    # ★ 重定位判据必须与 DP 初次拟合**同一口径**（LCS）。
    #   旧版用 `multiset_score`（字符多重集，不保序）⇒ 与 DP 的 LCS 判据不一致，
    #   实测造成 10,602 行整体右移 +1 的系统性错配（v12 轮 1）。
    from lhm_align_row7 import build_codes
    VB, VL, vmap = build_codes(vtexts, -1)
    # ★ 两侧必须用**同一张码表**（以韵句侧为准），否则字符码不可比
    RB, RL, _ = build_codes(rtexts, -1, vmap)

    # 倒序册：单调性检查要反向
    rev_vols = set()
    for x in (a.reverse_vols or "").split(","):
        x = x.strip()
        if x:
            rev_vols.add(int(x))
    row_is_rev = np.zeros(M, dtype=bool)
    if rev_vols:
        try:
            anch = json.load(open(os.path.join(OUTDIR, "vol_anchor8.json"),
                                  encoding="utf-8"))
            for f, inf in anch.items():
                if "附册" in f:
                    continue
                if inf.get("vol") in rev_vols:
                    row_is_rev[int(inf["r0"]):int(inf["r1"])] = True
        except Exception as e:
            print("  ⚠ 倒序册标记读取失败：%r" % (e,), flush=True)
    print("  倒序册（单调检查反向）：%s  共 %d 行"
          % (sorted(rev_vols) if rev_vols else "无", int(row_is_rev.sum())), flush=True)

    # 候选重定位（只处理低置信度的已对齐行）
    total_prop = 0
    total_applied = 0
    total_rejected = 0
    all_off = collections.Counter()
    for it in range(max(1, a.iters)):
        cand = []
        for ri in range(M):
            v = int(row2v[ri])
            if v < 0:
                continue
            if float(vconf[ri]) >= a.conf:
                continue
            if not rtexts[ri]:
                continue
            cand.append((ri, v))
        print("  [轮 %d] 待重定位行 %d（相似度 < %.2f）"
              % (it + 1, len(cand), a.conf), flush=True)

        prop = {}
        off_hist = collections.Counter()
        # ---- 批量 LCS 打分（判据与 DP 初次拟合一致）----
        K = 2 * a.win + 1
        for b0 in range(0, len(cand), a.batch):
            chunk = cand[b0:b0 + a.batch]
            ris = np.array([c[0] for c in chunk], dtype=np.int64)
            vs = np.array([c[1] for c in chunk], dtype=np.int64)
            cc = np.zeros((len(chunk), K, 7), dtype=np.int32)
            cl = np.zeros((len(chunk), K), dtype=np.int32)
            for k, off in enumerate(range(-a.win, a.win + 1)):
                vv = np.clip(vs + off, 0, n_v - 1)
                cc[:, k, :] = VB[vv]
                cl[:, k] = VL[vv]
            lc = lcs_pairs(RB[ris], RL[ris], cc, cl)
            den = np.minimum(RL[ris][:, None].astype(np.float32),
                             cl.astype(np.float32))
            sc = lc / np.maximum(den, 1.0)
            for t, (ri, v) in enumerate(chunk):
                cur_s = float(sc[t, a.win])            # 原判（偏移 0）
                k_best = int(sc[t].argmax())
                best_s = float(sc[t, k_best])
                best_v = int(np.clip(v + (k_best - a.win), 0, n_v - 1))
                # 改判条件：明显更优 + 绝对分数达标
                if best_v != v and best_s >= a.min_score and (best_s - cur_s) >= a.margin:
                    prop[ri] = (v, best_v, cur_s, best_s)
                    off_hist[best_v - v] += 1
        total_prop += len(prop)
        all_off.update(off_hist)
        print("  [轮 %d] 候选改判 %d 行，位移分布 %s"
              % (it + 1, len(prop), dict(sorted(off_hist.items()))), flush=True)

        # ---- 应用：必须保持全局单调 ----
        applied = 0
        rejected = 0
        order = sorted(prop.keys())
        for ri in order:
            old_v, new_v, cs, bs = prop[ri]
            p = ri - 1
            while p >= 0 and row2v[p] < 0:
                p -= 1
            prev_v = int(row2v[p]) if p >= 0 else -1
            q = ri + 1
            while q < M and row2v[q] < 0:
                q += 1
            next_v = int(row2v[q]) if q < M else n_v
            # 倒序册：行序与韵句序天然相反 ⇒ 单调性检查反向
            if row_is_rev[ri]:
                ok = (prev_v < 0 or new_v < prev_v) and (new_v > next_v)
            else:
                ok = new_v > prev_v and new_v < next_v
            if ok:
                if v2row[old_v] == ri:
                    v2row[old_v] = -1
                row2v[ri] = new_v
                v2row[new_v] = ri
                vconf[ri] = bs
                applied += 1
            else:
                rejected += 1
        total_applied += applied
        total_rejected += rejected
        print("  [轮 %d] 改判成功 %d，因单调性拒绝 %d"
              % (it + 1, applied, rejected), flush=True)
        if not applied:
            break

    # ---- 复核 ----
    seq = row2v[row2v >= 0]
    dec = int((np.diff(seq) <= 0).sum())
    np.savez_compressed(a.out, row2v=row2v, v2row=v2row, vconf=vconf, rowmeta=rowmeta)
    print("  合计：候选 %d，成功改判 %d，拒绝 %d，位移分布 %s"
          % (total_prop, total_applied, total_rejected, dict(sorted(all_off.items()))))
    print("  全局单调性违例：%d 处 %s" % (dec, "✓" if dec == 0 else "✗"))
    print("  命中行 %d / %d（%.2f%%），认领韵句 %d / %d（%.2f%%）"
          % (int((row2v >= 0).sum()), M, 100.0 * (row2v >= 0).sum() / M,
             int((v2row >= 0).sum()), n_v, 100.0 * (v2row >= 0).sum() / n_v))
    if dec:
        print("  ⚠ 仍有违例，需再跑一次单调化", flush=True)
    print("  -> %s" % a.out)
    print("用时 %.0fs" % (time.time() - t0))
    json.dump({"proposed": total_prop,
               "applied": total_applied, "rejected": total_rejected,
               "offset_hist": {str(k): v for k, v in all_off.items()},
               "mono_violations": dec,
               "hit": int((row2v >= 0).sum()), "rows": M,
               "claimed": int((v2row >= 0).sum()), "verses": n_v},
              open(a.report, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
