# -*- coding: utf-8 -*-
"""**补字位置置换检验**（E-4j 第四步，修正版）。

════════════════════════════════════════════════════════════════════
为什么重写
════════════════════════════════════════════════════════════════════
E-33 的枚举设计有缺陷（单缺字行的三个方案是同一个集合）⇒
「A 级方案是唯一最优 0%」是**枚举 artifact**，不是判据失效。

★ 改用**位置置换检验**（最干净、且完全不依赖底本以外的任何先验）：
  固定「补入 A 级位」这一组字，然后**把两个相邻 A 级位的字互换**
  ⇒ 若位置判据正确 ⇒ 互换后与底本的 LCS 相似度**必然下降**
  ⇒ 若不下降 ⇒ 那两个位置**无法区分**（判据不够强）

  同时做**单字替换检验**：把 A 级位的字换成**邻位的字**（位置错但字数对）
  ⇒ 相似度应下降。

★ 这个检验只用到「与底本的 LCS 相似度」这一个量，
  **不用平仄、不用韵部、不用任何底本之外的先验**
  ⇒ 独立性最强。

★ 同时导出**人工审阅样本**（50 条）供逐条核对 —— 人工是终极判据。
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


def lcs_len(a, b):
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


def build_filled(a_s, b_s, pairs, fill_map):
    """fill_map: {底本位置 -> 底本该位的字}（可指定任意字）。"""
    ch_at = {}
    for (ia, ib) in pairs:
        ch_at[ib] = a_s[ia]
    out = []
    for j in range(len(b_s)):
        if j in fill_map:
            out.append(fill_map[j])
        elif j in ch_at:
            out.append(ch_at[j])
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(BASE, "logs", "e34_fill_swap.json"))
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
        A_pos = [j for (j, g, _, _) in per if g == "A"]
        if not A_pos:
            continue
        stat["rows_with_A"] += 1

        # 基准方案：按 A 级位填底本字
        base_map = dict((j, b_s[j]) for j in A_pos)
        filled_base = build_filled(a_s, b_s, pairs, base_map)
        sim_base = lcs_len(filled_base, b_s) / max(1, len(b_s))

        # ---- ① 单字替换检验：把某 A 级位的字换成**邻位（不在 A 级里）的字** ----
        # 找一个「非 A 级、非已配对」的底本位置作为替换源（即 C/B 级缺字位或末位）
        src = None
        for j in range(len(b_s)):
            if j not in A_pos and j not in set(p[1] for p in pairs):
                src = j
                break
        if src is not None and len(A_pos) >= 1:
            tgt = A_pos[0]
            if b_s[src] != b_s[tgt]:
                bad_map = dict(base_map)
                bad_map[tgt] = b_s[src]
                filled_bad = build_filled(a_s, b_s, pairs, bad_map)
                sim_bad = lcs_len(filled_bad, b_s) / max(1, len(b_s))
                if sim_base > sim_bad + 1e-9:
                    stat["replace_drops"] += 1
                elif abs(sim_base - sim_bad) < 1e-9:
                    stat["replace_same"] += 1
                else:
                    stat["replace_rises"] += 1

        # ---- ② 相邻 A 级位互换检验 ----
        if len(A_pos) >= 2:
            j1, j2 = A_pos[0], A_pos[1]
            if b_s[j1] != b_s[j2]:
                swap_map = dict(base_map)
                swap_map[j1] = b_s[j2]
                swap_map[j2] = b_s[j1]
                filled_sw = build_filled(a_s, b_s, pairs, swap_map)
                sim_sw = lcs_len(filled_sw, b_s) / max(1, len(b_s))
                if sim_base > sim_sw + 1e-9:
                    stat["swap_drops"] += 1
                elif abs(sim_base - sim_sw) < 1e-9:
                    stat["swap_same"] += 1
                else:
                    stat["swap_rises"] += 1

        # ---- ③ 基准方案是否完全吻合 ----
        if sim_base >= 1.0 - 1e-9:
            stat["base_perfect"] += 1
        else:
            stat["base_imperfect"] += 1

        if len(samples) < a.sample and ri % 11 == 0:
            samples.append({
                "ri": ri, "v": v, "pi": int(pi), "li": int(li),
                "teng": _s2t.convert(txt)[:16],
                "bot": _s2t.convert(vtexts[v])[:16],
                "A_pos": [j + 1 for j in A_pos],
                "fill": _s2t.convert("".join(b_s[j] for j in A_pos)),
                "filled_base": _s2t.convert(filled_base)[:16],
                "sim_base": round(sim_base, 4),
            })

    n = max(1, stat["rows_with_A"])
    print("=== 补字位置置换检验（有 A 级位的行 %d）===" % stat["rows_with_A"])
    print()
    print("① 单字替换（把 A 级位的字换成别处的字）：")
    tot = stat["replace_drops"] + stat["replace_same"] + stat["replace_rises"]
    print("   相似度下降（位置正确 ✓）：%d（%.2f%%）"
          % (stat["replace_drops"], 100.0 * stat["replace_drops"] / max(1, tot)))
    print("   相似度不变（位置不可区分）：%d（%.2f%%）"
          % (stat["replace_same"], 100.0 * stat["replace_same"] / max(1, tot)))
    print("   相似度上升（判据反了 ✗）：%d（%.2f%%）"
          % (stat["replace_rises"], 100.0 * stat["replace_rises"] / max(1, tot)))
    print()
    print("② 相邻 A 级位互换：")
    tot2 = stat["swap_drops"] + stat["swap_same"] + stat["swap_rises"]
    print("   相似度下降（位置可区分 ✓）：%d（%.2f%%）"
          % (stat["swap_drops"], 100.0 * stat["swap_drops"] / max(1, tot2)))
    print("   相似度不变（位置不可区分）：%d（%.2f%%）"
          % (stat["swap_same"], 100.0 * stat["swap_same"] / max(1, tot2)))
    print("   相似度上升（✗）：%d（%.2f%%）"
          % (stat["swap_rises"], 100.0 * stat["swap_rises"] / max(1, tot2)))
    print()
    print("③ 基准方案（按 A 级位填底本字）与底本完全吻合：%d（%.2f%%）"
          % (stat["base_perfect"], 100.0 * stat["base_perfect"] / n))
    print()
    print("--- 人工审阅样本 ---")
    for s in samples[:40]:
        print("  誊=%-16s 底=%-16s 补位=%-10s 补字=%-6s 补后=%-16s sim=%.3f"
              % (s["teng"], s["bot"], s["A_pos"], s["fill"],
                 s["filled_base"], s["sim_base"]))

    rep = {"stat": dict(stat), "samples": samples}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print()
    print("耗时 %.1fs → %s" % (time.time() - t0, a.out))


if __name__ == "__main__":
    main()
