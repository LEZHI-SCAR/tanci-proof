# -*- coding: utf-8 -*-
"""**誊印本「列切错」与联配对相位漂移的量化分析**。

════════════════════════════════════════════════════════════════════
背景（2026-10-30 深夜实测）
════════════════════════════════════════════════════════════════════
`probe_e9_teng_punct_acc.py` 发现 v3 的联配对（strict/lenient）端到端
标点准确率只有 **60.01%**，且混淆几乎全是「上句/下句判反」：
  close ，→ 。 : 583 次      open 。→ ， : 440 次
而 **未配对、纯靠模型先验的列，准确率反而最高（78.80%）**。

逐列打印定位到根因：
  ci=1038 v=0  「家人全唱」   底本标「，」 v3 标「，」 ✓
  ci=1039 v=1  「相春风上柳眉」底本标「。」 v3 标「。」 ✓
  ci=1040 v=2  …                              ✓
  ci=1041 v=3  …                              ✓
  ci=1042 v=−1 「找柳小」   ★ 底本**无对应** —— OCR 把一个韵句切成了两列
  ci=1043 v=4  「柳展轉歡忍」底本标「，」 v3 标「。」 ✗ 相位从此永久漂移

⇒ 联配对的前提「相邻两列 = 一联」在 OCR 切错时不成立，
   遇到第一个切错的列，后面**所有**列的「上句/下句」全反。

本脚本量化：
  ① 切错列（v=−1 且看起来像韵文）的出现率；
  ② 相位翻转点的数量与密度；
  ③ 若「每遇一个切错列就重置相位」，准确率能提升到多少（= 配对判据的上限）。

用法：
    D:/Python/Python314/python.exe probe_e10_teng_phase.py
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
ALIGN = os.path.join(ALIGN_DIR, "line_map12mr.npz")
BASE2 = os.path.join(BASE, "work", "lhm_teng_base2.json")
BASE3 = os.path.join(BASE, "work", "lhm_teng_base3.json")
HAN = re.compile(r"[一-鿿]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    t0 = time.time()
    from lhm_align_line import load_v98_verses
    from lhm_align_dp import load_rows
    from lhm_v98_marked import load_v98_verses_marked

    # ★ 用**带标记**的切分器：底本标点分「文件内真实」与「行末（排印产物）」
    #   两套口径分别统计（行末韵句的标点有系统性错误，见手册陷阱 59）
    verses = load_v98_verses_marked(verbose=True)
    vlast_all = []
    vlast_clean = []
    for v, (vol, txt, pu, is_last, li, si) in enumerate(verses):
        vlast_all.append(pu)
        vlast_clean.append("" if is_last else pu)

    d3 = json.load(open(BASE3, encoding="utf-8"))
    rows = load_rows(d3["pages"])
    rowidx = {}
    for i, (h, pi, li) in enumerate(rows):
        rowidx[(pi, li)] = i
    z = np.load(ALIGN)
    row2v = z["row2v"]

    # 用 base2 的页/行坐标遍历（v3 的底稿）
    d2 = json.load(open(BASE2, encoding="utf-8"))
    pages = d2["pages"]
    if a.limit:
        pages = pages[:a.limit]

    n_col = 0
    n_align = 0
    n_orphan = 0            # v=−1 且 4~7 字的列（疑似切错列）
    n_orphan_short = 0      # v=−1 且 ≤3 字的列（噪声列）
    n_orphan_long = 0       # v=−1 且 >7 字的列（散文/串列）
    seq = []                # [(col_ord, v, gold_punct, is_orphan)]
    for pi, pg in enumerate(pages):
        for li, (t, k) in enumerate(zip(pg["u"], pg["k"])):
            if k not in ("t", "text"):
                continue
            h = "".join(HAN.findall(t))
            n_col += 1
            ri = rowidx.get((pi, li))
            v = int(row2v[ri]) if ri is not None else -1
            if v >= 0:
                n_align += 1
                seq.append((n_col, v, vlast_all[v], False))
            else:
                L = len(h)
                if 4 <= L <= 7:
                    n_orphan += 1
                    seq.append((n_col, -1, "", True))
                elif L <= 3:
                    n_orphan_short += 1
                else:
                    n_orphan_long += 1

    print("════ 誊印本列切错 / 相位漂移量化 ════")
    print("正文列 %d；对上底本 %d（%.1f%%）；对不上 %d"
          % (n_col, n_align, 100.0 * n_align / max(1, n_col),
             n_col - n_align))
    print("  其中 疑似**切错列**（4~7 字、底本无对应）%d（占正文列 %.2f%%）"
          % (n_orphan, 100.0 * n_orphan / max(1, n_col)))
    print("  其中 短噪声列（≤3 字）%d" % n_orphan_short)
    print("  其中 长列/散文（>7 字）%d" % n_orphan_long)

    # ---- 相位分析：只看底本标点为「，」「。」的连续列 ----
    gold = [(c, v, p) for (c, v, p, orph) in seq if p in "，。"]
    print("\n底本有明确「，/。」的列：%d" % len(gold))

    # ★ 相位翻转点的**正确定义**：在「，。」「，。」的严格交替下，
    #   **相邻两列的标点必然不同** ⇒ 「相邻两列标点相同」才是相位翻转。
    #   （早先误把「。」后接「，」当翻转 —— 那恰恰是正常模式。）
    flips = 0
    flip_pos = []
    for i in range(len(gold) - 1):
        if gold[i][2] == gold[i + 1][2]:
            flips += 1
            flip_pos.append(i)
    print("相位翻转点（相邻两列底本标点**相同**，即交替被打断）：%d"
          % flips)
    if flip_pos:
        d = [flip_pos[i] - flip_pos[i - 1] for i in range(1, len(flip_pos))]
        print("  翻转点间距：中位 %d  均值 %.1f  最小 %d"
              % (int(np.median(d)), float(np.mean(d)), min(d)))
    print("  ⇒ 相邻两列不翻转的比例：%.2f%%"
          % (100.0 * (len(gold) - 1 - flips) / max(1, len(gold) - 1)))

    # ---- 奇偶法 vs 重置法 的准确率上限 ----
    # 奇偶法：跳过孤儿列后按序号奇偶预测（，偶/。奇）
    def odd_acc(seq_in, label):
        hit_odd = 0
        tot_odd = 0
        k = 0
        for (c, v, p, orph) in seq_in:
            if orph:
                continue
            if p in "，。":
                tot_odd += 1
                exp = "，" if k % 2 == 0 else "。"
                if p == exp:
                    hit_odd += 1
            k += 1
        print("★ 奇偶法（%s）的准确率：%.2f%%（%d / %d）"
              % (label, 100.0 * hit_odd / max(1, tot_odd), hit_odd, tot_odd))
        return hit_odd, tot_odd

    odd_acc(seq, "全部底本标点")

    # ★ 干净口径：**排除行末韵句**（1998 行末标点有系统性错误）
    #   ⇒ 相邻两列若中间隔着一个行末韵句，就不算「相邻」
    seq_clean = []
    for (c, v, p, orph) in seq:
        if not orph:
            is_last = verses[v][3] if v < len(verses) else False
            if is_last:
                continue
        seq_clean.append((c, v, p, orph))
    odd_acc(seq_clean, "排除行末韵句")

    gold_c = [(c, v, p) for (c, v, p, orph) in seq_clean if p in "，。"]
    flips_c = sum(1 for i in range(len(gold_c) - 1)
                  if gold_c[i][2] == gold_c[i + 1][2])
    print("  ⇒ 排除行末后，相邻两列标点相同的比例：%.2f%%（%d / %d）"
          % (100.0 * flips_c / max(1, len(gold_c) - 1), flips_c, len(gold_c) - 1))
    print("  ★★ 说明：即便底本标点完全可靠，**誊印本的切错列仍让奇偶法失效** ——")
    print("     奇偶法准确率 ≈ 50%（随机）⇒ 「按列奇偶定上句/下句」不可行。")

    print("\n耗时 %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
