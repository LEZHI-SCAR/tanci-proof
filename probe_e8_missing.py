# -*- coding: utf-8 -*-
"""**誊印本缺字定位探针**（步骤 E 之后的下一条工作线）。

════════════════════════════════════════════════════════════════════
要回答的问题
════════════════════════════════════════════════════════════════════
誊印影印本**每竖行 = 一个 7 字七言韵句位**（手册 §3.1 版式实证），
OCR 丢字 ⇒ 该列只剩 5~6 字。
手册 §8.2 已统计「缺字 410,225」，但**校记里没有【缺字】段**：
只有【三】残字（誊印多出的字），没有「少掉的字该补什么、缺在第几格」。

本探针做两件事：
  ① **验证 `align_chars` 的 `miss` 语义**（合成样本 + 重建一致性 + 独立 LCS 复核）
     —— 这一步不能省：`miss` 是补字的唯一依据，
     若它把「OCR 讹字」误判成「缺字」，补字就会补出**版本异文**而非 OCR 讹字，
     反而污染校记（MEMORY 教训 #0：产物自洽 ≠ 产物正确）。
  ② 在真实数据上给缺字分布 + 抽样条目。

════════════════════════════════════════════════════════════════════
口径（与步骤 F 成品脚本 `lhm_make_product6.py` 严格一致）
════════════════════════════════════════════════════════════════════
  * 比对基准：**简体**（誊印 OCR 多繁体 → t2s；1998 本是简体）
  * 显示：**繁体**（校记是给人读的；OCR 的简体化是伪影）
  * 行序：`load_rows(pages)`（k=='t'、汉字 ≥3、跳过附册），与 `line_map12mr.npz` 的
    row2v 下标**逐行对齐**（rowmeta = [页号, 行号] 可回查）
  * 底本韵句：`load_v98_verses()`（1998 是印刷本，标点可靠）

用法：
    D:/Python/Python314/python.exe probe_e8_missing.py --limit 0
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
import opencc

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
HAN = re.compile(r"[一-鿿]")

_t2s = opencc.OpenCC("t2s")
_s2t = opencc.OpenCC("s2t")

ALIGN = os.path.join(BASE, "work", "lhm_align_page", "line_map12mr.npz")
BASES = [
    os.path.join(BASE, "work", "lhm_teng_base3.json"),
    os.path.join(BASE, "work", "lhm_teng_base2.json"),
]


# ===========================================================================
# 独立实现：最长公共子序列（LCS），用于交叉复核 align_chars 的 miss
# ===========================================================================
def lcs_pairs(a, b):
    """经典 LCS，返回配对位置列表 [(ia, ib)]（保序）。"""
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return []
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        ai = a[i]
        row, nrow = dp[i], dp[i + 1]
        for j in range(m - 1, -1, -1):
            if ai == b[j]:
                row[j] = nrow[j + 1] + 1
            else:
                x, y = nrow[j], row[j + 1]
                row[j] = x if x >= y else y
    out = []
    i = j = 0
    while i < n and j < m:
        if a[i] == b[j]:
            out.append((i, j))
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return out


def lcs_fill(a, b):
    """**独立复核用**：判断 a 是否为 b 的子序列（纯删除），若是则给出最左嵌入。

    与 align_chars 的 NW-DP **口径不同**：
      * NW：全局比对（匹配+2 / 不匹配−1 / 空位−1）⇒ 讹字会被配成 wrong；
      * 本函数：**只允许删除，不允许替换** ⇒ a 中含 b 里没有的字 ⇒ 判为不可判。
    在「纯缺字」行上，两者应当给出**同一个补集**；这构成对 NW 的独立交叉校验。
    """
    j = 0
    emb = []
    for ch in a:
        while j < len(b) and b[j] != ch:
            j += 1
        if j >= len(b):
            return None, None        # 不是子序列 ⇒ 含讹字，不可判
        emb.append(j)
        j += 1
    miss = [j for j in range(len(b)) if j not in set(emb)]
    return emb, miss


# ===========================================================================
# C1：合成样本 —— 验证 align_chars 的 miss / wrong / extra 语义
# ===========================================================================
def check_synthetic(align_chars):
    """造已知答案的样本，看 align_chars 是否给出期望的 miss/wrong/extra。

    期望（a = 誊印行，b = 底本 7 字韵句）：
      * 删 1 字          ⇒ miss = {删掉的那位}, extra = [], wrong = []
      * 删 2 字          ⇒ miss = 那 2 位
      * 替换 1 字为错字  ⇒ wrong = 1 处, miss = [], extra = []
      * 完全一致        ⇒ 全部空
    ★ 关键：**替换 1 字绝不能被误判成缺字**（否则补字会补出版本异文）。
    """
    from lhm_make_product6 import align_chars as AC
    base = "春風又綠江南岸"      # 7 字（繁体）
    ok = True
    print("── C1 合成样本 ──")
    for k in range(7):
        a = base[:k] + base[k + 1:]                       # 删第 k 字
        pairs, miss, wrong, extra = AC(a, base)
        exp_miss = [k]
        got = sorted(miss)
        good = (got == exp_miss and not extra)
        ok &= good
        print("  删第%d字 → miss %s (期望 %s) extra %s wrong %d  %s"
              % (k + 1, got, exp_miss, extra, len(wrong),
                 "OK" if good else "✗"))
    for k1, k2 in ((0, 3), (2, 5), (1, 6)):
        a = base[:k1] + base[k1 + 1:k2] + base[k2 + 1:]
        pairs, miss, wrong, extra = AC(a, base)
        exp = sorted([k1, k2])
        got = sorted(miss)
        good = (got == exp and not extra)
        ok &= good
        print("  删第%d,%d字 → miss %s (期望 %s)  %s"
              % (k1 + 1, k2 + 1, got, exp, "OK" if good else "✗"))
    for k in range(7):
        a = list(base)
        a[k] = "誤"
        a = "".join(a)
        pairs, miss, wrong, extra = AC(a, base)
        good = (not miss and not extra and len(wrong) == 1)
        ok &= good
        print("  改第%d字为错字 → wrong %d miss %s extra %s  %s"
              % (k + 1, len(wrong), miss, extra, "OK" if good else "✗"))
    # 一字缺 + 一字错（**删首字** + 第 3 位换成错字）
    a = base[1:2] + "誤" + base[3:]
    pairs, miss, wrong, extra = AC(a, base)
    good = (sorted(miss) == [0] and len(wrong) == 1 and not extra)
    ok &= good
    print("  缺首字+第3字错 → miss %s wrong %d extra %s  %s"
          % (sorted(miss), len(wrong), extra, "OK" if good else "✗"))
    # ★ 反例：讹字**不得**被误判成缺字（否则补字会补出版本异文）
    a = base[:2] + "誤" + base[3:]
    pairs, miss, wrong, extra = AC(a, base)
    good = (not miss and len(wrong) == 1 and not extra)
    ok &= good
    print("  仅第3字错（无缺字）→ miss %s wrong %d extra %s  %s"
          % (sorted(miss), len(wrong), extra, "OK" if good else "✗"))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 行（0=全书）")
    ap.add_argument("--sample", type=int, default=30)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    t0 = time.time()
    from lhm_make_product6 import align_chars
    from lhm_align_line import load_v98_verses
    from lhm_align_dp import load_rows

    # ---------------- C1 合成样本 ----------------
    ok1 = check_synthetic(align_chars)

    # ---------------- 载入真实数据 ----------------
    print("\n载入 1998 韵句 ...", flush=True)
    verses = load_v98_verses(verbose=True)
    vtexts = [v[1] for v in verses]
    n_v = len(vtexts)

    base_path = None
    for p in BASES:
        if os.path.exists(p):
            base_path = p
            break
    d = json.load(open(base_path, encoding="utf-8"))
    pages = d["pages"]
    rows = load_rows(pages)
    rtexts = [r[0] for r in rows]
    rsimp = [_t2s.convert(t) for t in rtexts]
    rhan = ["".join(HAN.findall(t)) for t in rsimp]
    M = len(rows)
    print("底稿 %s：页 %d，正文行 %d" % (os.path.basename(base_path), len(pages), M),
          flush=True)

    z = np.load(ALIGN)
    row2v = z["row2v"]
    v2row = z["v2row"]
    print("对齐表：%d 行 / %d 韵句" % (len(row2v), n_v), flush=True)

    N = M if not a.limit else min(a.limit, M)

    # ---------------- C2/C3/C4 + 统计 ----------------
    print("\n── C2/C3/C4 真实数据校验 ──", flush=True)
    n_bad_rebuild = 0
    n_bad_count = 0
    n_bad_lcs = 0
    n_ok_lcs = 0
    n_checked_rebuild = 0
    n_checked_count = 0
    n_checked_lcs = 0
    miss_hist = collections.Counter()
    miss_by_verse_len = collections.Counter()
    grade_hist = collections.Counter()
    miss_pos_A = []
    n_miss_rows = 0
    n_rows_aligned = 0
    n_rows_short = 0
    samples = []
    lcs_check_rows = []
    detail = []

    for ri in range(N):
        v = int(row2v[ri])
        if v < 0:
            continue
        n_rows_aligned += 1
        a_txt = rhan[ri]
        b_txt = vtexts[v]
        pairs, miss, wrong, extra = align_chars(a_txt, b_txt)

        # C2：重建一致性 —— 用 pairs/miss/wrong 重建底本句，必须逐字等于 b_txt
        if n_checked_rebuild < 200000:
            n_checked_rebuild += 1
            bmap = {}
            for ia, ib in pairs:
                bmap[ib] = a_txt[ia]
            rebuild = []
            for ib in range(len(b_txt)):
                rebuild.append(bmap.get(ib, None))
            # 未配对的位必须恰好是 miss 集；且 miss 集补上底本字后应等于 b_txt
            if set(miss) != set(range(len(b_txt))) - set(bmap.keys()):
                n_bad_rebuild += 1

        # C3：计数一致性 —— a 长度 ≤ b 长度且 extra 为空时，len(miss) 必须 = |b| − |a|
        if len(a_txt) <= len(b_txt) and not extra and len(miss) == len(b_txt) - len(a_txt):
            n_checked_count += 1
        elif len(a_txt) <= len(b_txt) and not extra:
            n_bad_count += 1

        if len(a_txt) <= 7:
            n_rows_short += 1
        if miss:
            # -------- 缺字可信度分级（须在抽样之前算）--------
            # A 级：每个缺字位的**两侧各 ≥2 位**都在 pairs 上且**逐位精确匹配**
            #       （与步骤 F「强锚定异文」同一判据）
            # B 级：不满足 A 级 ⇒ 缺字数可信，**具体位置不可信**
            exact = set()
            for ia, ib in pairs:
                if a_txt[ia] == b_txt[ib]:
                    exact.add(ib)
            grade = "A"
            for ib in miss:
                left = sum(1 for k in range(ib - 1, max(-1, ib - 3), -1)
                           if k in exact)
                right = sum(1 for k in range(ib + 1, min(len(b_txt), ib + 3))
                            if k in exact)
                if left < 2 or right < 2:
                    grade = "B"
                    break
            n_miss_rows += 1
            miss_hist[len(miss)] += 1
            miss_by_verse_len[(len(b_txt), len(a_txt), len(miss))] += 1
            if len(samples) < a.sample * 3:
                samples.append({
                    "row": ri, "v": v,
                    "teng": a_txt, "v98": b_txt,
                    "miss_pos": [x + 1 for x in miss],
                    "miss_chars": [b_txt[x] for x in miss],
                    "wrong": [(x[0] + 1, x[1] + 1, x[2], x[3]) for x in wrong],
                    "extra": [x + 1 for x in extra],
                    "grade": grade,
                })
            if len(detail) < 200000:
                detail.append({
                    "row": ri, "v": v,
                    "teng": a_txt, "v98": b_txt,
                    "miss_pos": [x + 1 for x in miss],
                    "miss_chars": [b_txt[x] for x in miss],
                })

        # C4：**独立交叉校验** —— 纯删除口径（a 是 b 的子序列）
        #     与 NW-DP 的 miss 比对。含讹字的行不在此口径下可判，跳过。
        if n_checked_lcs < 5000 and len(a_txt) <= 12 and len(b_txt) <= 12:
            emb, miss_ind = lcs_fill(a_txt, b_txt)
            if emb is not None:
                n_checked_lcs += 1
                if sorted(miss_ind) != sorted(miss):
                    n_bad_lcs += 1
                else:
                    n_ok_lcs += 1

        # -------- 缺字可信度分级 --------
        if miss:
            grade_hist[grade] += 1
            if grade == "A":
                miss_pos_A.extend(miss)

    print("  C2 重建一致性：检查 %d 行，失配 %d  %s"
          % (n_checked_rebuild, n_bad_rebuild, "OK" if n_bad_rebuild == 0 else "✗"))
    print("  C3 计数一致性：检查 %d 行，失配 %d  %s"
          % (n_checked_count, n_bad_count, "OK" if n_bad_count == 0 else "✗"))
    print("  C4 独立纯删除复核：检查 %d 行（纯缺字行），与 NW 不一致 %d，一致 %d  %s"
          % (n_checked_lcs, n_bad_lcs, n_ok_lcs,
             "OK" if n_bad_lcs == 0 else "✗"))

    # ---------------- 统计 ----------------
    print("\n── 统计（处理 %d 行）──" % N)
    print("  有对齐的行 %d（%.1f%%）" % (n_rows_aligned, 100.0 * n_rows_aligned / max(1, N)))
    print("  其中长度 ≤7 的行 %d（%.1f%%）" % (n_rows_short, 100.0 * n_rows_short / max(1, n_rows_aligned)))
    print("  含缺字的行 %d（占有对齐行 %.1f%%）"
          % (n_miss_rows, 100.0 * n_miss_rows / max(1, n_rows_aligned)))
    print("  缺字数直方图：%s" % dict(sorted(miss_hist.items())))
    tot_missing = sum(k * v for k, v in miss_hist.items())
    print("  缺字总字数 %d" % tot_missing)
    print("  可信度分级：A 级（缺字位两侧各 ≥2 字逐位精确匹配）%d 行 / "
          "B 级 %d 行  ⇒ A 级占比 %.1f%%"
          % (grade_hist["A"], grade_hist["B"],
             100.0 * grade_hist["A"] / max(1, sum(grade_hist.values()))))
    if grade_hist["A"]:
        print("  A 级可定位缺字数 %d 字" % len(miss_pos_A))

    print("\n── 抽样（A 级优先，前 %d 条）──" % a.sample)
    samples.sort(key=lambda s: (s["grade"] != "A", s["row"]))
    for s in samples[:a.sample]:
        print("  [%s] V%-7d 誊印「%s」底本「%s」缺第 %s 字 → 补「%s」%s"
              % (s["grade"], s["v"], s["teng"], s["v98"],
                 ",".join(str(x) for x in s["miss_pos"]),
                 "".join(s["miss_chars"]),
                 ("　异文 %s" % s["wrong"]) if s["wrong"] else ""))

    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump({"n_rows": N, "n_aligned": n_rows_aligned,
                       "n_miss_rows": n_miss_rows,
                       "miss_hist": {str(k): v for k, v in sorted(miss_hist.items())},
                       "total_missing": tot_missing,
                       "checks": {"C1_synth": bool(ok1),
                                  "C2_bad": n_bad_rebuild, "C2_n": n_checked_rebuild,
                                  "C3_bad": n_bad_count, "C3_n": n_checked_count,
                                  "C4_bad": n_bad_lcs, "C4_n": n_checked_lcs},
                       "samples": samples},
                      f, ensure_ascii=False, indent=1)
        print("\n-> %s" % a.out)
    print("耗时 %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
