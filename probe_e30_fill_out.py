# -*- coding: utf-8 -*-
"""**补字产出探针**（E-4j 第二步，修正版）。

════════════════════════════════════════════════════════════════════
为什么必须重写
════════════════════════════════════════════════════════════════════
E-29 的分级实现有 bug：把「位置被配对」当成了「字符逐位精确匹配」
⇒ 全部判成 B 级。修正后用**字符相等**重判。

同时 E-29 的抽样暴露了根本矛盾（★ 本探针要解决的核心问题）：

  誊「就微侍進身難」(6字)   底本「就能侥幸进身难」(7字)
      ⇒ 这里**不是缺字**，是 2 个字被 OCR 讹了（「侥幸」→「微侍」）
  誊「前齊上錦」(4字)        底本「階前齊上錦龍駒」(7字)
      ⇒ 这是**真缺 3 字**，且位置明确（缺第 1、6、7 位）

⇒ **「字数不足」≠「缺字」**。若直接照抄底本补齐，等于把**底本文字**
   灌进「誊印影印本自身的可读化版本」
   （產品定位：機械校對版 = 誊印本自身，**不是正文底本**）
   ⇒ 会**篡改异文**，制造又一起「产物内部自洽 ≠ 产物正确」。

════════════════════════════════════════════════════════════════════
分级判据（锚定式，逐位精确）
════════════════════════════════════════════════════════════════════
对每个「底本有、誊印无」的位置 j：
  * 左侧连续**逐位精确匹配**（字符相等）的字数 L
  * 右侧连续**逐位精确匹配**的字数 R
  * A 级：L ≥ 2 且 R ≥ 2  ⇒ 位置**双向锚定** ⇒ 可给具体补字
  * C 级：L ≥ 2 或  R ≥ 2  ⇒ 位置**单向锚定** ⇒ 可给具体补字（次级可信）
  * B 级：两侧都不够      ⇒ 位置不可信 ⇒ **只给缺字数**

★ **写回正文的硬门槛 = A 级**（双向锚定）：
   单向锚定（C 级）可能把「底本此处与誊印本不同」误判成缺字
   ⇒ C 级只进补记，不进正文。

★ **核心收益指标**：补齐后可到 **7 格**的行数
   —— 这才是「7 字句占比」的真实提升（补 1 字到 6 格仍是 6 字句）。
════════════════════════════════════════════════════════════════════
口径
  * 比对用**简体**（誊印 OCR 多繁体 → t2s；1998 本是简体）
  * 补字显示用**繁体**（s2t，OCR 的简体化是伪影）
  * 底本韵句：load_v98_verses()（1998 排印本，标点可靠）
  * 对齐表：line_map12mr.npz（rowmeta=[页,行]，row2v=v）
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


# ---------------------------------------------------------------- align_chars
def align_chars(a, b):
    """字符级对齐（Needleman-Wunsch：匹配 +2 / 不匹配 -1 / 空位 -1）。

    返回 (pairs, miss, wrong, extra)
      pairs : [(ia, ib)]        已配上的位置（含字符不同者）
      miss  : [ib]              底本有、誊印没有（**候选缺字位**）
      wrong : [(ia,ib,ac,bc)]   两边都有但字不同（**异文/讹字**）
      extra : [ia]              誊印有、底本没有（**串列残字**）
    """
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
    """对每个缺字位算左右**逐位精确匹配**长度，并定级。

    a, b : 简体化后的字符串（长度 = 字符数）
    miss : 底本中的缺字位置
    pairs: align_chars 的配对结果
    返回 list[(j, grade, L, R)]，grade ∈ {"A","C","B"}
    """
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
        if L >= 2 and R >= 2:
            g = "A"
        elif L >= 2 or R >= 2:
            g = "C"
        else:
            g = "B"
        out.append((j, g, L, R))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(BASE, "logs", "e30_fill_out.json"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sample", type=int, default=40)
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
    vh = [HAN.findall(t) for t in vtexts]

    z = np.load(ALIGN_NPZ, allow_pickle=True)
    row2v = z["row2v"]

    n_rows = len(rows)
    stat = collections.Counter()
    # 行级：只看**所有**缺字位都 ≥C 级（否则该行不能补）
    row_cls = collections.Counter()     # allA / hasC / hasB / other
    can7 = collections.Counter()        # 补齐后可到 7 格的行数
    n_fill_char = collections.Counter()  # 补字字数
    miss_hist = collections.Counter()   # 缺字数直方图（候选缺字位）
    filled_hist = collections.Counter() # 补齐后字数直方图

    samples = {"A": [], "C": [], "B": []}
    detail = []       # 每行：(ri, v, pi, li, grade, 誊, 底, 缺位, 补字)

    for ri, (txt, pi, li) in enumerate(rows):
        if ri >= len(row2v):
            break
        v = int(row2v[ri])
        if v < 0:
            stat["no_align"] += 1
            continue
        a_s = _t2s.convert(txt)
        b_s = _t2s.convert(vtexts[v])
        ha, hb = HAN.findall(a_s), HAN.findall(b_s)
        if len(hb) < 7:
            stat["bot_short"] += 1
            continue
        if len(ha) >= len(hb):
            stat["not_short"] += 1
            continue
        pairs, miss, wrong, extra = align_chars(a_s, b_s)
        if not miss:
            stat["no_miss"] += 1
            continue
        per = grade_misses(a_s, b_s, miss, pairs)
        stat["graded"] += 1
        miss_hist[len(miss)] += 1
        n_wrong = len(wrong)

        grades = set(g for (_, g, _, _) in per)
        if grades == {"A"}:
            row_cls["allA"] += 1
            line_grade = "A"
        elif "B" in grades:
            row_cls["hasB"] += 1
            line_grade = "B"
        elif "C" in grades:
            row_cls["hasC"] += 1
            line_grade = "C"
        else:
            row_cls["other"] += 1
            line_grade = "?"

        # 该行可补多少字（只补 A 级位；C 级位不入正文）
        n_a = sum(1 for (_, g, _, _) in per if g == "A")
        n_c = sum(1 for (_, g, _, _) in per if g == "C")
        n_fill_char[line_grade] += n_a
        # 补齐后字数（誊印字 + A 级补字；C 级不算）
        filled = len(ha) + n_a
        filled_hist[filled] += 1
        if filled >= 7:
            can7[line_grade] += 1

        if len(samples[line_grade]) < a.sample and ri % 91 == 0:
            samples[line_grade].append({
                "ri": ri, "v": v, "pi": int(pi), "li": int(li),
                "teng": _s2t.convert(txt)[:16],
                "bot": _s2t.convert(vtexts[v])[:16],
                "miss_pos": [j + 1 for j in miss],
                "A_pos": [j + 1 for (j, g, _, _) in per if g == "A"],
                "C_pos": [j + 1 for (j, g, _, _) in per if g == "C"],
                "wrong": [(x[2], x[3]) for x in wrong][:4],
                "n_wrong": n_wrong,
            })

    print("=== 行级 ===")
    for k in sorted(stat):
        print("  %-14s %d" % (k, stat[k]))
    print()
    print("行级分级（全缺字位同级）：")
    for k in ("allA", "hasC", "hasB", "other"):
        print("  %-6s %d 行" % (k, row_cls[k]))
    print()
    print("候选缺字数直方图（缺字位个数）：", dict(sorted(miss_hist.items())[:8]))
    print("A 级可补字数：", dict(n_fill_char))
    print()
    print("★ 补齐（A 级）后可到 7 格：")
    for g in ("allA", "hasC", "hasB"):
        print("  %-6s %d 行" % (g, can7[g]))
    print("  合计：%d 行" % sum(can7.values()))
    print()
    print("补齐后字数分布 top：", dict(sorted(filled_hist.items())[:10]))

    for g in ("A", "C", "B"):
        if not samples[g]:
            continue
        print("--- %s 级样例 ---" % g)
        for s in samples[g][:12]:
            print("  誊=%-16s 底=%-16s A位=%-10s C位=%-8s 讹=%d %s"
                  % (s["teng"], s["bot"], s["A_pos"], s["C_pos"], s["n_wrong"],
                     s["wrong"]))

    rep = {
        "stat": dict(stat),
        "row_cls": dict(row_cls),
        "miss_hist": dict(miss_hist),
        "n_fill_char": dict(n_fill_char),
        "can7": dict(can7),
        "filled_hist": dict(filled_hist),
        "samples": samples,
    }
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print()
    print("耗时 %.1fs → %s" % (time.time() - t0, a.out))


if __name__ == "__main__":
    main()
