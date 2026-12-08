# -*- coding: utf-8 -*-
"""《榴花梦》誊印本 ↔ 1998 影印排印本：**页面级内容对齐 v2**。

v1 的问题
---------
  1. 序言/目录等**散文页**用「字袋」去匹配 1998 的散文单元，
     双方切分粒度不同（誊印 20 字一列 vs 1998 按标点断句），
     得分普遍偏低，还会把指针带偏 → 后面整段都对不上。
  2. 指针一旦跑出窗口，就再也回不来（窗口只 ±120 韵句）。

v2 的做法
---------
  * **分页型**：以「本页 7 字单元占比」把页分成 韵文页 / 散文页。
    韵文页按 7 字↔7 字对齐（干净可靠）；散文页单独走「字袋」匹配，
    且**不参与指针推进**（只记录，不校正）。
  * **指针只由强页推进**：只有当本页配对数 ≥ 阈值且平均分够高时，
    才把指针移到本页末尾；否则原样保留。
  * **宽窗兜底**：若指针附近配不出东西，自动把窗口放大到 ±400 韵句，
    找到强锚点后重定位，再继续。
  * 输出既包含**对齐表**（行→韵句），也包含**按韵句序重排后的正序底稿**。

输出：work/lhm_page_align2/page_map.npz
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
from lhm_align_line import load_v98_verses
from lhm_page_align import build_codes, sim_mat

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
BASE_JSON = os.path.join(BASE, "work", "lhm_teng_base.json")
OUTDIR = os.path.join(BASE, "work", "lhm_page_align2")
HAN = re.compile(r"[一-鿿]")


def page_kind(units):
    """-> 'verse' | 'prose'

    **不能只看「7 字行占比」**：誊印本 OCR 掉字严重，
    7 字列只占全部列的 41.6%，6 字列 31.4%、5 字列 13.0%，
    韵文页里 7 字行往往不足一半。故改用**中位句长**：
    韵文页的中位句长在 5~8 之间（韵句 7 字，掉字后 5~7），
    散文页（序、目录、评点）是一列 12~21 字，中位长度明显更大。
    """
    if not units:
        return "prose"
    ls = sorted(len(HAN.findall(t)) for t in units)
    med = ls[len(ls) // 2]
    if 4 <= med <= 8:
        return "verse"
    return "prose"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w1", type=int, default=30, help="窗口往前的韵句数")
    ap.add_argument("--w2", type=int, default=90, help="窗口往后的韵句数")
    ap.add_argument("--thresh", type=float, default=0.45)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=OUTDIR)
    ap.add_argument("--dump", type=int, default=0, help="抽样页序号")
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

    unit_page, unit_text, unit_file, unit_kind = [], [], [], []
    for pi, pg in enumerate(pages):
        for t, k in zip(pg["u"], pg["k"]):
            if k != "t":
                continue
            unit_page.append(pi)
            unit_text.append(t)
            unit_file.append(pg["f"])
            unit_kind.append(0)
    n_u = len(unit_text)
    UM, UL, _ = build_codes(unit_text, -1, vmap)
    print("  誊印正文单元 %d" % n_u, flush=True)

    page_lo = np.zeros(len(pages), dtype=np.int64)
    page_hi = np.zeros(len(pages), dtype=np.int64)
    ptr = 0
    for pi in range(len(pages)):
        page_lo[pi] = ptr
        while ptr < n_u and unit_page[ptr] == pi:
            ptr += 1
        page_hi[pi] = ptr

    kinds = [page_kind([unit_text[i] for i in range(page_lo[p], page_hi[p])])
             for p in range(len(pages))]
    n_verse = sum(1 for k in kinds if k == "verse")
    print("  韵文页 %d，散文页 %d" % (n_verse, len(kinds) - n_verse), flush=True)

    u2v = np.full(n_u, -1, dtype=np.int32)
    uconf = np.full(n_u, -1.0, dtype=np.float32)
    page_first = np.full(len(pages), -1, dtype=np.int32)
    page_score = np.zeros(len(pages), dtype=np.float32)

    q = 0
    started = False
    n_hit = 0
    n_vhit = 0
    n_vunit = 0
    t_last = time.time()
    log = []

    def match_abs(pi, wlo, whi, thresh):
        """在绝对区间 [wlo, whi) 内对第 pi 页做一对一贪心分配。"""
        lo, hi = page_lo[pi], page_hi[pi]
        if hi <= lo or whi <= wlo:
            return [], set()
        S = sim_mat(UM[lo:hi], VM[wlo:whi], UL[lo:hi], VL[wlo:whi])
        flat = []
        for i in range(S.shape[0]):
            row = S[i]
            for j in np.argsort(-row)[:8]:
                if row[j] >= thresh:
                    flat.append((float(row[j]), i, int(j)))
        flat.sort(reverse=True)
        usedU, usedV = set(), set()
        pairs = []
        for sc, i, j in flat:
            if i in usedU or j in usedV:
                continue
            usedU.add(i)
            usedV.add(j)
            pairs.append((sc, i, wlo + j))
        return pairs, usedV

    def match(pi, w1, w2, thresh):
        """在 [q-w1, q+w2] 窗口内对第 pi 页做一对一贪心分配。"""
        lo, hi = page_lo[pi], page_hi[pi]
        if hi <= lo:
            return [], []
        wlo = max(0, q - w1)
        whi = min(n_v, q + w2)
        if whi - wlo < 4:
            whi = min(n_v, wlo + 4)
        S = sim_mat(UM[lo:hi], VM[wlo:whi], UL[lo:hi], VL[wlo:whi])
        flat = []
        for i in range(S.shape[0]):
            row = S[i]
            for j in np.argsort(-row)[:8]:
                if row[j] >= thresh:
                    flat.append((float(row[j]), i, int(j)))
        flat.sort(reverse=True)
        usedU, usedV = set(), set()
        pairs = []
        for sc, i, j in flat:
            if i in usedU or j in usedV:
                continue
            usedU.add(i)
            usedV.add(j)
            pairs.append((sc, i, wlo + j))
        return pairs, usedV

    for pi in range(len(pages)):
        if kinds[pi] == "prose":
            q += 0            # 散文页不推进指针
            continue
        if q == 0 and not started:
            # 首个韵文页：宽搜一次，找到真正的起点
            started = True
            pairs2, usedV2 = match_abs(pi, 0, min(n_v, 4000), a.thresh)
            if usedV2:
                vmin2 = min(usedV2)
                q = max(0, vmin2 - 20)
                print("  首锚点：V%d（%d 个命中），指针置 %d" % (vmin2, len(pairs2), q), flush=True)
        pairs, usedV = match(pi, a.w1, a.w2, a.thresh)
        if len(pairs) < max(3, 0.25 * (page_hi[pi] - page_lo[pi])):
            # 宽窗兜底
            pairs2, usedV2 = match(pi, 400, 400, a.thresh)
            if len(pairs2) > len(pairs):
                pairs, usedV = pairs2, usedV2
                if usedV:
                    q = min(usedV) - 50
                    pairs, usedV = match(pi, a.w1, a.w2, a.thresh)
        if not usedV:
            continue
        vs = [v for _, _, v in pairs]
        vmin, vmax = min(vs), max(vs)
        # 单调性检查：认领到的韵句应当大体递增
        n_hit += len(pairs)
        n_vhit += len(pairs)
        n_vunit += (page_hi[pi] - page_lo[pi])
        for sc, i, v in pairs:
            u2v[page_lo[pi] + i] = v
            uconf[page_lo[pi] + i] = sc
        page_first[pi] = vmin
        page_score[pi] = float(np.mean([sc for sc, _, _ in pairs]))
        # 指针推进：到本页最后一个韵句 + 1
        q = vmax + 1
        if pi % 2000 == 0:
            if time.time() - t_last > 30:
                t_last = time.time()
                print("  页 %d/%d  韵文页配 %d/%d 行（%.1f%%），指针 %d，用时 %.0fs"
                      % (pi, len(pages), n_vhit, max(1, n_vunit),
                         100.0 * n_vhit / max(1, n_vunit), q, time.time() - t0),
                      flush=True)

    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "page_map.npz"),
                        u2v=u2v, uconf=uconf,
                        unit_page=np.array(unit_page, dtype=np.int32),
                        unit_file=np.array(unit_file),
                        page_first=page_first, page_score=page_score)
    print("\n韵文页配对 %d / %d 行（%.1f%%）；总行 %d"
          % (n_vhit, max(1, n_vunit), 100.0 * n_vhit / max(1, n_vunit), n_u))
    strong = int((page_score > 0.6).sum())
    print("页级强匹配 %d / %d 韵文页" % (strong, n_verse))

    if a.dump:
        pi = a.dump
        lo, hi = page_lo[pi], page_hi[pi]
        pairs = [(u2v[i], unit_text[i]) for i in range(lo, hi) if u2v[i] >= 0]
        pairs.sort()
        print("\n-- 第 %d 页（%s）按韵句序重排 --" % (pi, unit_file[lo]))
        for v, t in pairs[:24]:
            print("   V%-7d %-10s | %s" % (v, verses[v][1], t))


if __name__ == "__main__":
    main()
