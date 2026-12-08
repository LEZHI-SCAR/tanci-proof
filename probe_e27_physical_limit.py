# -*- coding: utf-8 -*-
"""**探针：v<0 的行到底是不是「底本里没有的内容」？（E-4j 决定性验证）**

════════════════════════════════════════════════════════════════════
前面的发现链
════════════════════════════════════════════════════════════════════
1. 「无 ri」10,377 列 = **正常过滤**（附册 + 汉字<3 短行）⇒ 不是对齐表的锅。
2. 「v<0」32,739 行 = 主因；其中卷一「序」区 1,014 行（1998 底本没有《序》）。
3. 未对齐行构成 **6,975 个连续块**；块两侧的已对齐韵句号**常常相同**
   ⇒ 说明全局 DP 是**整块跳过**的，块内行没有消耗任何底本韵句。
4. 抽样核对 4 行小块：「欺我英能不只道」「碧芳住步微一笑」
   —— 在底本里**完全找不到**（精确匹配 0 命中）；
   最佳近似只有 0.143 / 0.429，
   而底本 v=296 是「碧芳笑道休胡说」（**同情节、不同措辞**）。

⇒ ★ 假说：**v<0 的行 = 1998 排印本里根本没有对应文字的誊印本内容**
  （序 / 底本删节 / 底本改写 / 誊印本独有的异文段落）。
  ⇒ 若成立 ⇒ **这部分是物理上不可对齐的**，
     「扩展对齐覆盖」这条路**根本走不通**。

本脚本做**全书规模**的决定性验证：
① 逐块统计「块两侧韵句号之差」= 该块在底本侧**消耗了几个韵句**；
   ⇒ 若绝大多数是 **0** ⇒ 底本侧没有对应内容（假说成立）。
② 对「消耗了韵句」的块（底本侧有对应），抽样算**块内最佳相似度**：
   ⇒ 这才是**真正可救**的部分。
③ 汇总：**可救上限** = ②的规模。
"""
import os
import re
import sys
import json
import time
import argparse
import collections

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
ALIGN_DIR = os.path.join(BASE, "work", "lhm_align_page")
BASE3 = os.path.join(BASE, "work", "lhm_teng_base3.json")
HAN = re.compile(r"[\u3400-\u9fff]")


def lcs_len(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0] * (len(b) + 1)
        for j, cb in enumerate(b, 1):
            if ca == cb:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = cur[j - 1] if cur[j - 1] >= prev[j] else prev[j]
        prev = cur
    return prev[-1]


def sim(a, b):
    if not a or not b:
        return 0.0
    return lcs_len(a, b) / float(min(len(a), len(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()

    d = json.load(open(BASE3, encoding="utf-8"))
    pages = d["pages"]
    z = np.load(os.path.join(ALIGN_DIR, "line_map12m.npz"), allow_pickle=True)
    r2v = z["row2v"]
    rm = z["rowmeta"]
    M = len(r2v)

    prev_v = np.full(M, -1, dtype=np.int64)
    next_v = np.full(M, len(z["v2row"]), dtype=np.int64)
    last = -1
    for i in range(M):
        prev_v[i] = last
        if int(r2v[i]) >= 0:
            last = int(r2v[i])
    last = len(z["v2row"])
    for i in range(M - 1, -1, -1):
        next_v[i] = last
        if int(r2v[i]) >= 0:
            last = int(r2v[i])

    # ---- 分块 ----
    blocks = []
    start = None
    for i in range(M):
        if int(r2v[i]) < 0:
            if start is None:
                start = i
        else:
            if start is not None:
                blocks.append((start, i - 1))
                start = None
    if start is not None:
        blocks.append((start, M - 1))

    # ---- ① 块在底本侧消耗了几个韵句 ----
    span_hist = collections.Counter()
    n_rows_span0 = 0
    n_rows_span_gt0 = 0
    blk_of_span0 = 0
    for (s, e) in blocks:
        lo = int(prev_v[s])
        hi = int(next_v[e])
        span = hi - lo - 1          # 块在底本侧「跳过」的韵句数
        span = max(0, span)
        nb = e - s + 1
        span_hist[min(span, 10)] += 1
        if span == 0:
            blk_of_span0 += 1
            n_rows_span0 += nb
        else:
            n_rows_span_gt0 += nb

    print("  未对齐块 %d，块内行合计 %d" % (len(blocks), n_rows_span0 + n_rows_span_gt0))
    print()
    print("  ★ ① 块在底本侧「跳过」的韵句数（= 底本侧是否有对应内容）：")
    for k in sorted(span_hist):
        lbl = "%d" % k if k < 10 else ">=10"
        print("    跳过 %-4s 个韵句：%5d 块" % (lbl, span_hist[k]))
    print("    ⇒ 跳过 0 个韵句（底本侧**无对应内容**）：%d 块 / %d 行"
          % (blk_of_span0, n_rows_span0))
    print("    ⇒ 跳过 ≥1 个韵句（底本侧**有对应**）  ：%d 行" % n_rows_span_gt0)

    # ---- ② 对「有对应」的块抽样算最佳相似度 ----
    from lhm_v98_marked import load_v98_verses_marked
    verses = load_v98_verses_marked(verbose=True)
    vtext = ["".join(HAN.findall(v[1])) for v in verses]

    cand_blocks = []
    for (s, e) in blocks:
        lo = int(prev_v[s])
        hi = int(next_v[e])
        if hi - lo - 1 > 0:
            cand_blocks.append((s, e, lo, hi))
    print()
    print("  ② 对「底本侧有对应」的 %d 块做最佳相似度抽样：" % len(cand_blocks))

    step = max(1, len(cand_blocks) // 400)
    picked = cand_blocks[::step][:400]
    buckets = collections.Counter()
    n_pick_rows = 0
    for (s, e, lo, hi) in picked:
        v0 = max(0, lo)
        v1 = min(len(vtext), hi)
        if v1 <= v0:
            continue
        for ri in range(s, e + 1):
            pi, li = int(rm[ri][0]), int(rm[ri][1])
            txt = "".join(HAN.findall(pages[pi]["u"][li]))
            if not txt:
                continue
            best = 0.0
            for v in range(v0, v1):
                s2 = sim(txt, vtext[v])
                if s2 > best:
                    best = s2
            n_pick_rows += 1
            if best >= 0.999:
                buckets["≈1.0 完美匹配"] += 1
            elif best >= 0.85:
                buckets["0.85~1.0 高度相似"] += 1
            elif best >= 0.60:
                buckets["0.60~0.85 中等"] += 1
            elif best >= 0.35:
                buckets["0.35~0.60 低"] += 1
            else:
                buckets["<0.35 对不上"] += 1

    tot = sum(buckets.values())
    print("    抽样行 %d：" % n_pick_rows)
    for k, v in sorted(buckets.items(), key=lambda x: -x[1]):
        print("      %-18s %5d  %5.1f%%" % (k, v, 100.0 * v / max(1, tot)))

    # ---- ③ 可救上限估算 ----
    perfect_rate = buckets.get("≈1.0 完美匹配", 0) / max(1, tot)
    high_rate = (buckets.get("≈1.0 完美匹配", 0)
                 + buckets.get("0.85~1.0 高度相似", 0)) / max(1, tot)
    print()
    print("  ⇒ ③ 可救上限（在「底本侧有对应」的 %d 行里）：" % n_rows_span_gt0)
    print("     完美匹配率 %.1f%% ⇒ 上限约 %d 行"
          % (100 * perfect_rate, round(n_rows_span_gt0 * perfect_rate)))
    print("     含高度相似 %.1f%% ⇒ 上限约 %d 行"
          % (100 * high_rate, round(n_rows_span_gt0 * high_rate)))
    print("  ⇒ 底本侧**无对应内容**的行：%d（%.1f%%）⇒ **物理不可对齐**"
          % (n_rows_span0, 100.0 * n_rows_span0 / max(1, M)))

    res = {"n_blocks": len(blocks),
           "span_hist": {str(k): v for k, v in sorted(span_hist.items())},
           "n_blocks_span0": blk_of_span0,
           "n_rows_span0": n_rows_span0,
           "n_rows_span_gt0": n_rows_span_gt0,
           "sample_rows": n_pick_rows, "buckets": dict(buckets),
           "perfect_rate": round(perfect_rate, 4),
           "high_rate": round(high_rate, 4),
           "recoverable_perfect": round(n_rows_span_gt0 * perfect_rate),
           "recoverable_high": round(n_rows_span_gt0 * high_rate)}
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print("\n-> %s" % a.out)
    print("耗时 %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
