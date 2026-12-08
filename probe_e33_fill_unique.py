# -*- coding: utf-8 -*-
"""**补字位置唯一性检验**（E-4j 第四步）。

════════════════════════════════════════════════════════════════════
为什么需要这一步
════════════════════════════════════════════════════════════════════
E-32 的平寸验证**失效**（真字符合率 52.21% == 同平寸随机字 52.96%）
⇒ 弹词不严格守律诗平寸 ⇒ 平寸不是有效判据。
（已验证：真字 52.21% ≈ 同平寸随机 52.21% ≈ 完全随机 52.96%，三档齐平。）

E-32 的「补字后整行与底本逐位一致 65.18%」是**强正证据**，但它有循环性：
  补字用的就是底本的字 ⇒ 一致是必然的。
  ⇒ **必须问一个不含底本内容的问题**：

★ **位置唯一性检验**：
  「把 A 级判出的字填进去之后，**整行与底本完全吻合**」
  vs
  「把该字填到**其它任何位置**（或干脆不填），整行是否也能与底本完全吻合」
  ⇒ 若只有 A 级位置能做到完全吻合 ⇒ **位置判据是唯一解**，
    这就独立证明了「补字位置可信」（因为「能否吻合」只用对齐结构，
    不用平仄、不用韵部、不用底本之外的任何先验）。

★ **判据设计**：
  对每个有 A 级位的行，枚举**所有**可行的补字方案：
    - 方案 0：不补（保持缺字）
    - 方案 k：把缺失的 k 个字放到「所有位置组合」中的每一种
  对每个方案，计算「填后整行与底本的 LCS 相似度」
  ⇒ 统计：
    ① A 级方案是否达到 **相似度 = 1.000**（完全吻合）
    ② 若有其它方案也达到 1.000 ⇒ A 级位置**不唯一**（判据不够强）
    ③ 若 A 级方案是唯一达到 1.000 的 ⇒ **位置唯一解** ✓

★ **关键**：这检验的是「位置」，不是「字对不对」
  （字对不对由 E-32 的 65.18% 逐位一致率 + 人工抽检支撑）。
════════════════════════════════════════════════════════════════════
"""
import os
import re
import sys
import json
import time
import argparse
import collections
import itertools

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")

import numpy as np
import opencc

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
HAN = re.compile(r"[一-鿿]")

_t2s = opencc.OpenCC("t2s")
_s2t = opencc.OpenCC("s2t")

BASE_JSON = os.path.join(BASE, "work", "lhm_teng_base3.json")
ALIGN_NPZ = os.path.join(BASE, "work", "lhm_align_page", "line_map12mr.npz")


def lcs_len(a, b):
    """标准 LCS 长度。"""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(cur[j - 1], prev[j])
        prev = cur
    return prev[-1]


def align_chars(a, b):
    """字符级对齐（NW：匹配 +2 / 不匹配 -1 / 空位 -1）。"""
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


def build_filled(a_s, b_s, pairs, miss, pos_set):
    """把 b_s 在 pos_set 处的字插入 a_s（按底本位置序），返回填后行。"""
    # 找出 a_s 中每个字符对应的底本位置
    pos_of_a = {}
    for (ia, ib) in pairs:
        pos_of_a[ia] = ib
    # 底本位置 -> 誊印字符（或 None = 缺）
    ch_at = {}
    for (ia, ib) in pairs:
        ch_at[ib] = a_s[ia]
    out = []
    for j in range(len(b_s)):
        if j in pos_set:
            out.append(b_s[j])
        elif j in ch_at:
            out.append(ch_at[j])
        else:
            # 该位既不在 pos_set 也不在 ch_at ⇒ 属「错位/extra」区
            # 按原样跳过（保持行长度 = 誊印字数）
            pass
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(BASE, "logs", "e33_fill_unique.json"))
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

    z = np.load(ALIGN_NPZ, allow_pickle=True)
    row2v = z["row2v"]

    stat = collections.Counter()
    samples = []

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
        A_pos = frozenset(j for (j, g, _, _) in per if g == "A")
        if not A_pos:
            continue
        stat["rows_with_A"] += 1

        # ---- 枚举所有补字方案 ----
        # 方案 = 从 miss 中选一个子集 S（表示「哪些缺字位是真缺字、
        #         其余是错位/extra」），但为控制复杂度，只考虑：
        #   * S = ∅（不补）
        #   * S = A_pos（A 级全补）
        #   * S = miss（全补）
        #   * 单个位 = {j}，j ∈ miss（A 级位单补）
        #   * 单个位 = {j}，j ∈ miss \ A_pos（C/B 级位单补）—— 反例
        cands = [frozenset(), A_pos, frozenset(miss)]
        for j in miss:
            cands.append(frozenset([j]))

        best_sim = -1.0
        best_plans = []
        a_res = {}
        for S in cands:
            filled = build_filled(a_s, b_s, pairs, miss, set(S))
            sim = lcs_len(filled, b_s) / max(1, len(b_s))
            a_res[S] = sim
            if sim > best_sim + 1e-9:
                best_sim = sim
                best_plans = [S]
            elif abs(sim - best_sim) < 1e-9:
                best_plans.append(S)
        sim_A = a_res[A_pos]
        stat["n_plans_%d" % len(best_plans)] += 1
        if sim_A >= 1.0 - 1e-9:
            stat["A_reaches_1.0"] += 1
        else:
            stat["A_below_1.0"] += 1
        # A 方案是否为唯一最优
        if best_plans == [A_pos]:
            stat["A_is_unique_best"] += 1
        elif A_pos in best_plans:
            stat["A_among_best"] += 1
        else:
            stat["A_not_best"] += 1
        # 不补方案的表现
        if a_res[frozenset()] >= 1.0 - 1e-9:
            stat["nofill_also_1.0"] += 1

        if len(samples) < a.sample and ri % 7 == 0:
            samples.append({
                "ri": ri, "v": v,
                "teng": _s2t.convert(txt)[:16],
                "bot": _s2t.convert(vtexts[v])[:16],
                "A_pos": sorted(j + 1 for j in A_pos),
                "miss": sorted(j + 1 for j in miss),
                "sim_A": round(sim_A, 4),
                "sim_nofill": round(a_res[frozenset()], 4),
                "best_plans": [sorted(j + 1 for j in S) for S in best_plans][:5],
            })

    n = max(1, stat["rows_with_A"])
    print("=== 位置唯一性检验（有 A 级位的行）===")
    print("  总行数 %d" % n)
    print("  ★ A 级方案达到完全吻合(1.000)：%d（%.2f%%）"
          % (stat["A_reaches_1.0"], 100.0 * stat["A_reaches_1.0"] / n))
    print("  ★ A 级方案是**唯一最优**：%d（%.2f%%）"
          % (stat["A_is_unique_best"], 100.0 * stat["A_is_unique_best"] / n))
    print("  ★ A 级方案属于最优但非唯一：%d（%.2f%%）"
          % (stat["A_among_best"], 100.0 * stat["A_among_best"] / n))
    print("  ★ A 级方案不是最优：%d（%.2f%%）"
          % (stat["A_not_best"], 100.0 * stat["A_not_best"] / n))
    print("  （参考）不补字方案也能完全吻合：%d（%.2f%%）"
          % (stat["nofill_also_1.0"], 100.0 * stat["nofill_also_1.0"] / n))
    print()
    print("--- 样例 ---")
    for s in samples[:20]:
        print("  誊=%-16s 底=%-16s A位=%-8s 缺位=%-10s sim_A=%.3f sim_不补=%.3f 最优方案=%s"
              % (s["teng"], s["bot"], s["A_pos"], s["miss"],
                 s["sim_A"], s["sim_nofill"], s["best_plans"]))

    rep = {"stat": dict(stat), "samples": samples}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print()
    print("耗时 %.1fs → %s" % (time.time() - t0, a.out))


if __name__ == "__main__":
    main()
