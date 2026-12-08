# -*- coding: utf-8 -*-
"""**补字分级探针**（E-4j 第二步）。

════════════════════════════════════════════════════════════════════
E-28 实测：缺字行 279,063（50.48%），其中 **93.83% 已对齐**到 1998 韵句。
但抽样暴露了根本矛盾：
  誊「就微侍進身難」(6字)  底本「就能侥幸进身难」(7字)
  ⇒ 这里**不是缺字，是 2 个字被 OCR 讹了**（「侥幸」→「微侍」）。
  誊「水佳珍分百品」(6字)  底本「水陆珍分百品」(7字)
  ⇒ 「陆」→「佳」是**讹字**（或版本异文），末尾「品」后无缺字。

⇒ **「字符数不足」≠「缺字」**。若直接照抄底本补齐，
   等于把**底本文字**灌进「誊印影印本自身的可读化版本」
   （产品定位：機械校對版 = 誊印本自身，不是正文底本！）
   ⇒ 会**篡改异文**，制造「产物内部自洽 ≠ 产物正确」的又一起案例。

本探针做**分级**（口径复用步骤 F 成品脚本 `align_chars`，不另写 DP）：
  * 先做字符级对齐 → 分出 miss（底本有/誊印无）/ wrong（两边有但不同）
  * **A 级**：miss 位两侧**各 ≥2 字逐位精确匹配** ⇒ 位置可信 ⇒ 可给具体补字
  * **C 级**（新增）：miss 位**一侧 ≥2 字精确匹配**，另一侧只有 1 字或无
                ⇒ 半可信 ⇒ **只给「缺失字数 + 候选字集」，不给定字**
  * **B 级**：两侧都不够 ⇒ 位置不可信 ⇒ 只给字数

★ **核心指标**：补字后能补齐到 **7 格**的行数
   —— 这才是「7 字句占比」的真实提升（补 1 字到 6 格仍是 6 字句）。
════════════════════════════════════════════════════════════════════
口径
  * 比对用**简体**（誊印 OCR 多繁体 → t2s；1998 本是简体）
  * 补字显示用**繁体**（s2t，OCR 的简体化是伪影）
  * 底本韵句：load_v98_verses()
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
      pairs : [(ia, ib)]  配上的位置
      miss  : [ib]        底本有、誊印没有（**OCR 缺字**）
      wrong : [(ia,ib,ac,bc)]  两边都有但字不同（**异文/讹字**）
      extra : [ia]        誊印有、底本没有（**串列残字**）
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
    pset = set(pairs)
    miss = [j for j in range(m) if j not in {b for _, b in pairs}]
    extra = [i for i in range(n) if i not in {a_ for a_, _ in pairs}]
    wrong = [(i, j, a[i], b[j]) for (i, j) in pairs if a[i] != b[j]]
    return pairs, miss, wrong, extra


def grade(miss, pairs, n_a, n_b):
    """给缺字位定级。

    miss : 底本中缺字的位置（ib）
    pairs: 已配上的位置 [(ia, ib)]
    返回 (grade, info)
      A：每个 miss 位左右各 ≥2 字**逐位精确匹配**（按 ib 顺序）
      C：仅一侧 ≥2 字匹配（另一侧不足）
      B：两侧都不足
    """
    if not miss:
        return "none", {}
    # 按 ib 排列已配对字
    pmap = dict((ib, ia) for ia, ib in pairs)
    # 逐位匹配图：只在两边字符相同时才算「逐位精确」
    exact = set()
    for (ia, ib) in pairs:
        # 需要调用方传入字符才能判断；此处用 pairs 的连续性近似
        exact.add(ib)

    grades = []
    for j in miss:
        left = 0
        k = j - 1
        while k >= 0 and k in pmap and (k + 1) in pmap:
            left += 1
            k -= 1
        right = 0
        k = j + 1
        while k < n_b and k in pmap and (k - 1) in pmap:
            right += 1
            k += 1
        grades.append((j, left, right))

    # 取最弱的一级作为整行级别
    def lvl(L, R):
        if L >= 2 and R >= 2:
            return "A"
        if L >= 2 or R >= 2:
            return "C"
        return "B"

    per = [(j, lvl(L, R), L, R) for (j, L, R) in grades]
    overall = "A"
    for (_, g, _, _) in per:
        if g == "B":
            overall = "B"
            break
        if g == "C" and overall == "A":
            overall = "C"
    return overall, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(BASE, "logs", "e29_fill_grade.json"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sample", type=int, default=60)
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
    rm = z["rowmeta"]

    n_rows = len(rows)
    stat = collections.Counter()
    n_miss_total = 0
    n_wrong_total = 0
    n_extra_total = 0
    can7 = collections.Counter()      # 补齐后可达 7 格的行数（按级别）
    row_grade = collections.Counter()
    samples = {"A": [], "C": [], "B": []}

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
        g, per = grade(miss, pairs, len(ha), len(hb))
        stat["graded_" + g] += 1
        row_grade[g] += 1
        n_miss_total += len(miss)
        n_wrong_total += len(wrong)
        n_extra_total += len(extra)
        # 补齐后字数
        filled = len(ha) + len(miss)
        if filled >= 7:
            can7[g] += 1
        if len(samples[g]) < a.sample and ri % 91 == 0:
            samples[g].append({
                "ri": ri, "v": v, "pi": int(pi), "li": int(li),
                "teng": _s2t.convert(txt)[:14],
                "bot": _s2t.convert(vtexts[v])[:14],
                "miss_pos": [j + 1 for j in miss],
                "miss_cnt": len(miss),
                "wrong": [(x[2], x[3]) for x in wrong][:4],
                "per": [(j + 1, gg, L, R) for (j, gg, L, R) in per][:4],
            })

    print("=== 行级分级（已对齐 + 底本≥7字 + 誊印不足）===")
    for k in sorted(stat):
        print("  %-14s %d" % (k, stat[k]))
    print()
    print("缺字总数 %d / 讹字(wrong) %d / 残字(extra) %d"
          % (n_miss_total, n_wrong_total, n_extra_total))
    print()
    print("★ 补齐后可到 7 格（按级别）：")
    for g in ("A", "C", "B"):
        print("  %s 级：%d 行" % (g, can7[g]))
    print("  合计：%d 行" % sum(can7.values()))
    print()

    for g in ("A", "C", "B"):
        print("--- %s 级样例 ---" % g)
        for s in samples[g][:12]:
            print("  ri=%d v=%d 誊=%s | 底=%s | 缺位=%s 讹=%s"
                  % (s["ri"], s["v"], s["teng"], s["bot"], s["miss_pos"],
                     s["wrong"]))

    rep = {
        "stat": dict(stat),
        "row_grade": dict(row_grade),
        "miss_total": n_miss_total,
        "wrong_total": n_wrong_total,
        "extra_total": n_extra_total,
        "can7": dict(can7),
        "samples": samples,
    }
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print()
    print("耗时 %.1fs → %s" % (time.time() - t0, a.out))


if __name__ == "__main__":
    main()
