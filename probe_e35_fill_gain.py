# -*- coding: utf-8 -*-
"""**补字收益量化探针**（E-4j 第五步）。

════════════════════════════════════════════════════════════════════
要回答的问题
════════════════════════════════════════════════════════════════════
补字到底能改善哪个指标、改善多少？

★ 已有的交叉表证据（探针 e-列字数 × role）：
  短列（3~6 字）的标点来源**已经 70% 来自底本**（bottom）+
  23% 来自 bottom_last ⇒ **补字不改善标点来源**（那是覆盖率问题）。
  ⇒ 补字只可能改善一件事：**7 字句占比**（段长从 6 → 7）。

★ 收益上限推导：
  补字是**逐行**（逐韵句位）做的，7 字句是**逐段**统计的。
  一行 = 一个韵句位 = 一列（7 格）。行缺字 ⇒ 列短 ⇒ 段短。
  ⇒ 补字把「缺字行」补成 7 字 ⇒ 该行从「1 个短段」变成「1 个 7 字段」。

  但要注意：补字后**串列切分**也可能变化（列长变了 ⇒ 切点变了）
  ⇒ 本探针只算「**整列一句**」（R1）路径的收益，这是最干净的口径。

★ 三档口径分别算：
  A 档：只补 A 级位（双向锚定，位置唯一解已被置换检验证明 100%）
  C 档：A 级 + C 级位（单向锚定，位置**未**被证明唯一）
  D 档：全部缺字位（位置完全不可信 ⇒ 仅作上限参考）

★ 同时算：补字后**标点来源**会不会变
  （补字后列长变 ⇒ 是否会从「整列一句」变成「串列切分」？）
════════════════════════════════════════════════════════════════════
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

BASE_JSON = os.path.join(BASE, "work", "lhm_teng_base3.json")
ALIGN_NPZ = os.path.join(BASE, "work", "lhm_align_page", "line_map12mr.npz")


def align_chars(a, b):
    if not a or not b:
        return [], list(range(len(b))), [], list(range(len(a)))
    mp = {}
    ca, cb = [], []
    for ch in a:
        ca.append(mp.setdefault(ch, len(mp)))
    for ch in b:
        cb.append(mp.setdefault(ch, len(mp)))
    v = np.array(ca, dtype=np.int32)
    t = np.array(cb, dtype=np.int32)
    n, m = len(v), len(t)
    NEG = np.float32(-1e18)
    F = np.full((n + 1, m + 1), NEG, dtype=np.float32)
    ptr = np.zeros((n + 1, m + 1), dtype=np.int8)
    F[0, 0] = 0.0
    F[0, 1:] = np.arange(1, m + 1, dtype=np.float32) * -1.0
    ptr[0, 1:] = 2
    F[1:, 0] = np.arange(1, n + 1, dtype=np.float32) * -1.0
    ptr[1:, 0] = 1
    eq = (v[:, None] == t[None, :])
    sc = np.where(eq, 2.0, -1.0).astype(np.float32)
    jj = np.arange(1, m + 1, dtype=np.float32)
    for i in range(1, n + 1):
        diag = F[i - 1, :-1] + sc[i - 1]
        up = F[i - 1, 1:] - 1.0
        cand = np.maximum(diag, up)
        X = np.maximum.accumulate(cand + jj)
        best = X - jj
        F[i, 1:] = best
        p = np.where(diag >= best, 0, np.where(up >= best, 1, 2))
        ptr[i, 1:] = p
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ptr[i, j] == 0:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or ptr[i, j] == 1):
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    pib = set(b for _, b in pairs)
    pia = set(a_ for a_, _ in pairs)
    miss = [j for j in range(m) if j not in pib]
    extra = [i for i in range(n) if i not in pia]
    wrong = [(i, j, a[i], b[j]) for (i, j) in pairs if a[i] != b[j]]
    return pairs, miss, wrong, extra


def grade_misses(a, b, miss, pairs):
    exact = set(ib for (ia, ib) in pairs if a[ia] == b[ib])
    m = len(b)
    out = []
    for j in miss:
        L = 0
        k = j - 1
        while k >= 0 and k in exact:
            L += 1
            k -= 1
        R = 0
        k = j + 1
        while k < m and k in exact:
            R += 1
            k += 1
        g = "A" if (L >= 2 and R >= 2) else ("C" if (L >= 2 or R >= 2) else "B")
        out.append((j, g, L, R))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(BASE, "logs", "e35_fill_gain.json"))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    t0 = time.time()
    from lhm_align_dp import load_rows
    from lhm_align_line import load_v98_verses

    pages = json.load(open(BASE_JSON, encoding="utf-8"))["pages"]
    if a.limit:
        pages = pages[:a.limit]
    rows = load_rows(pages)
    verses = load_v98_verses(verbose=False)
    vtexts = [v[1] for v in verses]

    z = np.load(ALIGN_NPZ, allow_pickle=True)
    row2v = z["row2v"]

    # ---- 基线：全书段数（与 audit 表口径一致）----
    # audit 表：file/page/line/col 是**列**；nseg 是该列切出的段数
    # 这里按行统计：每行 = 1 列；段数 = 1（若 ≤7 格）或按 7 网格切
    def segs_of(n):
        if n <= 7:
            return [n]
        k = n // 7
        rem = n % 7
        out = [7] * k
        if rem:
            if rem < 4 and out:
                out[-1] += rem
            else:
                out.append(rem)
        return out

    tot_segs = 0
    tot_len7 = 0
    for ri, (txt, pi, li) in enumerate(rows):
        n = len(HAN.findall(txt))
        for L in segs_of(n):
            tot_segs += 1
            if L == 7:
                tot_len7 += 1
    print("=== 基线（誊印行级；行=列）===")
    print("  总段数 %d   7 字段 %d（%.2f%%）"
          % (tot_segs, tot_len7, 100.0 * tot_len7 / max(1, tot_segs)))

    # ---- 补字后 ----
    gain = {"A": [0, 0], "AC": [0, 0], "ALL": [0, 0]}
    n_rows_filled = collections.Counter()
    len_change = collections.Counter()

    for ri, (txt, pi, li) in enumerate(rows):
        if ri >= len(row2v):
            break
        v = int(row2v[ri])
        if v < 0:
            continue
        a_s = _t2s.convert(txt)
        b_s = _t2s.convert(vtexts[v])
        ha, hb = HAN.findall(a_s), HAN.findall(b_s)
        if len(hb) < 7 or len(ha) >= len(hb):
            continue
        pairs, miss, wrong, extra = align_chars(a_s, b_s)
        if not miss:
            continue
        per = grade_misses(a_s, b_s, miss, pairs)
        A_set = set(j for (j, g, _, _) in per if g == "A")
        C_set = set(j for (j, g, _, _) in per if g == "C")
        all_set = set(j for j in miss)

        for key, S in (("A", A_set), ("AC", A_set | C_set), ("ALL", all_set)):
            if not S:
                continue
            newn = len(ha) + len(S)
            n_rows_filled[key] += 1
            len_change[(key, len(ha), newn)] += 1
            # 该行补字后的段
            old_segs = segs_of(len(ha))
            new_segs = segs_of(newn)
            gain[key][0] += len(new_segs)
            gain[key][1] += sum(1 for L in new_segs if L == 7)

    print()
    print("=== 补字后（行级）===")
    for key, label in (("A", "A 级（双向锚定）"),
                       ("AC", "A+C 级（单向锚定）"),
                       ("ALL", "全部缺字位（仅参考）")):
        ns, n7 = gain[key]
        old_segs = tot_segs
        old_7 = tot_len7
        # 未改动行的段数不变 ⇒ 新总段数 = 旧 - 旧段 + 新段
        new_total = old_segs + (ns - 0)   # 需扣掉这些行原本的段数
        # 精确算：这些行原本贡献的段数
        old_contrib = 0
        for (k, o, nw), c in len_change.items():
            if k == key:
                old_contrib += c * len(segs_of(o))
        new_total = old_segs - old_contrib + ns
        new_7 = old_7 - 0
        # 原 7 字段数（这些行里原本有 7 段的要扣）
        old_7_contrib = 0
        for (k, o, nw), c in len_change.items():
            if k == key:
                old_7_contrib += c * sum(1 for L in segs_of(o) if L == 7)
        new_7 = old_7 - old_7_contrib + gain[key][1]
        print("  %-22s 改动行 %-7d 总段 %-8d 7字段 %-8d 7字占比 %.2f%%（基线 %.2f%%，%+.2f 点）"
              % (label, ns, new_total, new_7,
                 100.0 * new_7 / max(1, new_total),
                 100.0 * tot_len7 / max(1, tot_segs),
                 100.0 * new_7 / max(1, new_total) - 100.0 * tot_len7 / max(1, tot_segs)))

    print()
    print("=== 行长变化分布（A 级）===")
    ch = collections.Counter()
    for (k, o, nw), c in len_change.items():
        if k == "A":
            ch[(o, nw)] += c
    for (o, nw), c in sorted(ch.items()):
        if nw == 7:
            print("  %d 字 → 7 字：%d 行  ★ 变成 7 字句" % (o, c))

    rep = {
        "baseline": {"segs": tot_segs, "len7": tot_len7},
        "gain": {k: {"segs": v[0], "len7": v[1]} for k, v in gain.items()},
        "n_rows_filled": dict(n_rows_filled),
        "len_change": {"%s|%d|%d" % k: v for k, v in len_change.items()},
    }
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print()
    print("耗时 %.1fs → %s" % (time.time() - t0, a.out))


if __name__ == "__main__":
    main()
