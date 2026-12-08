# -*- coding: utf-8 -*-
"""《榴花梦》誊印本 ↔ 1998 影印排印本：**页面级内容对齐**。

背景
----
誊印 OCR 的行序是「竖栏右→左、栏内下→上」，与正确阅读顺序相反。
根因在 `ocr_pipeline.py` 的 `reorder()` 用 (-cx,-cy) 排序。
正解是重跑检测拿框坐标再按 (x聚类, cy升序) 重排 —— 但全书 29,995 页
重跑 OCR 需要十几到几十小时。

本页做的是**另一条不依赖几何的路线**：直接用 1998 正文的内容去认领誊印的行。

为什么内容能定序
----------------
* 誊印本与 1998 本是同一部书，只是版本不同（讹字、缺字、异文）；
* 一页 20 来行、约 150 字，**作为字袋**（无序）在 1998 里滑动匹配，
  位置唯一且极稳 —— 因为每一页的内容在全书里都只出现一次；
* 认领到 1998 韵句序号后，**按序号重排本页各行**，就得到正确阅读顺序；
  同时这一页的行↔韵句映射，就是校对所需的「对齐」。

于是本脚本一步同时给出：
  * 正确阅读顺序（可重建一份正序底稿）；
  * 行↔韵句对齐表（可做字符级校订）。

评分
----
m = 韵句与列的字符多重集重合数（各自封顶）
score = m / sqrt(lv * lt)
  * 正常列（7×7）：m=6 时 0.86 —— 强匹配；
  * 合并列（13 字装 2 句）：m=6 时 0.63 —— 仍可接受；
  * 20 字散文列 vs 7 字韵句：m=5 时 0.42 —— 被压低，避免散文误配韵句。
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
import lhm_align_sent as L
from lhm_align_line import load_v98_verses

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
BASE_JSON = os.path.join(BASE, "work", "lhm_teng_base.json")
OUTDIR = os.path.join(BASE, "work", "lhm_page_align")


# ---------------------------------------------------------------- 编码
def build_codes(seqs, sentinel, mp=None):
    n = len(seqs)
    M = np.full((n, 7), sentinel, dtype=np.int32)
    Lg = np.zeros(n, dtype=np.int32)
    if mp is None:
        mp = {}
    for i, s in enumerate(seqs):
        Lg[i] = len(s)
        for j, ch in enumerate(s[:7]):
            c = mp.get(ch)
            if c is None:
                c = len(mp)
                mp[ch] = c
            M[i, j] = c
    return M, Lg, mp


def sim_mat(VB, TB, lv, lt):
    """VB:(a,7) TB:(b,7) -> (a,b) 多重集重合率（sqrt 归一）。

    **必须屏蔽填充位**：码表用哨兵补齐到 7 列，若两侧哨兵相同，
    短行（如 2 字）的填充位会两两相等，凭空贡献 25 次「重合」，
    使 2 字行对任何短韵句都拿满分 —— 实测「堂挥」对「一卷」得 1.00。
    这里显式把超出各自长度的位置置为无效。
    """
    p = np.arange(7)
    okv = (p[None, :] < lv[:, None])[:, None, :, None]   # (a,1,7,1) 屏蔽韵句侧填充
    okt = (p[None, :] < lt[:, None])[None, :, None, :]   # (1,b,1,7) 屏蔽列侧填充
    eq = (VB[:, None, :, None] == TB[None, :, None, :]) & okv & okt
    cnt = eq.sum(axis=(2, 3)).astype(np.float32)
    np.minimum(cnt, lv[:, None].astype(np.float32), out=cnt)
    np.minimum(cnt, lt[None, :].astype(np.float32), out=cnt)
    den = np.sqrt(np.maximum(lv[:, None].astype(np.float32), 1) *
                  np.maximum(lt[None, :].astype(np.float32), 1))
    return cnt / den


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w1", type=int, default=40, help="窗口往前的韵句数")
    ap.add_argument("--w2", type=int, default=120, help="窗口往后的韵句数")
    ap.add_argument("--thresh", type=float, default=0.45, help="接受阈值")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 页")
    ap.add_argument("--out", default=OUTDIR)
    ap.add_argument("--dump", type=int, default=8)
    a = ap.parse_args()

    t0 = time.time()
    print("载入底稿 ...", flush=True)
    d = json.load(open(BASE_JSON, encoding="utf-8"))
    pages = d["pages"]
    if a.limit:
        pages = pages[:a.limit]
    print("  %d 页" % len(pages), flush=True)

    print("载入 1998 韵句 ...", flush=True)
    verses = load_v98_verses(verbose=True)
    n_v = len(verses)
    VM, VL, vmap = build_codes([x[1] for x in verses], -1)
    print("  编码完成（%.0fs）" % (time.time() - t0), flush=True)

    # ---- 誊印侧的全局单元表（只取正文行 't'）----
    unit_page = []       # 每个正文单元属于第几页
    unit_text = []
    unit_file = []
    for pi, pg in enumerate(pages):
        for t, k in zip(pg["u"], pg["k"]):
            if k != "t":
                continue
            unit_page.append(pi)
            unit_text.append(t)
            unit_file.append(pg["f"])
    n_u = len(unit_text)
    UM, UL, _ = build_codes(unit_text, -1, vmap)
    print("  誊印正文单元 %d" % n_u, flush=True)

    # 逐页的单元下标区间
    page_lo = np.zeros(len(pages), dtype=np.int64)
    page_hi = np.zeros(len(pages), dtype=np.int64)
    ptr = 0
    for pi in range(len(pages)):
        page_lo[pi] = ptr
        while ptr < n_u and unit_page[ptr] == pi:
            ptr += 1
        page_hi[pi] = ptr

    u2v = np.full(n_u, -1, dtype=np.int32)
    uconf = np.full(n_u, -1.0, dtype=np.float32)
    page_first = np.full(len(pages), -1, dtype=np.int32)

    q = 0                     # 当前窗口起点（1998 韵句下标）
    n_hit = 0
    n_page_ok = 0
    bad_pages = []
    t_last = time.time()
    for pi, pg in enumerate(pages):
        lo, hi = page_lo[pi], page_hi[pi]
        if hi <= lo:
            continue
        # --- 窗口 ---
        wlo = max(0, q - a.w1)
        whi = min(n_v, q + a.w2)
        if whi - wlo < 4:
            whi = min(n_v, wlo + 4)
        S = sim_mat(UM[lo:hi], VM[wlo:whi], UL[lo:hi], VL[wlo:whi])
        # --- 贪心一对一分配 ---
        flat = []
        for i in range(S.shape[0]):
            row = S[i]
            for j in np.argsort(-row)[:6]:
                if row[j] >= a.thresh:
                    flat.append((float(row[j]), i, int(j)))
        flat.sort(reverse=True)
        usedU, usedV = set(), set()
        for sc, i, j in flat:
            if i in usedU or j in usedV:
                continue
            usedU.add(i)
            usedV.add(j)
            u2v[lo + i] = wlo + j
            uconf[lo + i] = sc
            n_hit += 1
        # --- 推进指针 ---
        if usedV:
            vmin = wlo + min(usedV)
            vmax = wlo + max(usedV)
            page_first[pi] = vmin
            q = max(vmin, vmax - 1)
            if len(usedV) >= 3:
                n_page_ok += 1
            else:
                bad_pages.append((pi, len(usedV)))
        else:
            bad_pages.append((pi, 0))
        if pi % 2000 == 0:
            if time.time() - t_last > 30:
                t_last = time.time()
                print("  页 %d/%d  已配 %d 行（%.1f%%），指针 %d，用时 %.0fs"
                      % (pi, len(pages), n_hit, 100.0 * n_hit / max(1, n_u),
                         q, time.time() - t0), flush=True)

    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "page_map.npz"),
                        u2v=u2v, uconf=uconf, unit_page=np.array(unit_page, dtype=np.int32),
                        unit_file=np.array(unit_file), page_first=page_first)
    print("\n配对 %d / %d 行（%.1f%%）；页级成功 %d / %d"
          % (n_hit, n_u, 100.0 * n_hit / max(1, n_u), n_page_ok, len(pages)))
    print("弱页 %d 个，前 20: %s" % (len(bad_pages), bad_pages[:20]))

    # --- 抽样检查：把某页的行按认领到的韵句序号排序，看是否读得通 ---
    if a.dump:
        print("\n=== 抽样：本页按韵句序号重排 ===")
        for pi in (a.dump, 100, 300):
            if pi >= len(pages):
                continue
            lo, hi = page_lo[pi], page_hi[pi]
            pairs = [(u2v[i], unit_text[i - lo]) for i in range(lo, hi) if u2v[i] >= 0]
            pairs.sort()
            if not pairs:
                continue
            print("\n-- 第 %d 页（%s）--" % (pi, unit_file[lo]))
            print("   1998 : " + " | ".join(verses[v][1] for v, _ in pairs[:14]))
            print("   誊印 : " + " | ".join(t for _, t in pairs[:14]))


if __name__ == "__main__":
    main()
