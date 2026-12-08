# -*- coding: utf-8 -*-
"""**补字独立验证探针**（E-4j 第三步）。

════════════════════════════════════════════════════════════════════
要回答的问题
════════════════════════════════════════════════════════════════════
A 级补字（两侧各 ≥2 字逐位精确匹配）能不能**写进正文**？
光靠「分级」自证是循环论证 —— 必须有**独立判据**。

可用��独立判据（按可信度排序）：

  ★ ① 韵脚硬约束（最强）
     弹词联句的**末字**必须落在韵部表里；且**相邻联句末字不同韵**
     （`tanci_rules.is_verse_pair` 的硬约束：《再生缘》实测末字相同率仅 0.1%）。
     ⇒ 若补字后该句末字变成「韵部已知 + 与邻句不同韵」，
        而补字前「韵部未知」⇒ **补字引入了合理的韵脚**（强正证据）。
     ⇒ 反向：补字后末字韵部与邻句**相同** ⇒ 补字可疑（强负证据）。

  ② 邻句末字不同字（次强）
     相邻 7 字句末字相同率仅 0.1% ⇒ 补字后末字与邻句末字**不同**是必要的。

  ③ 联内位置结构（弱）
     弹词一联 = 上句（，）+ 下句（。）⇒ 补字不应改变这个交替结构。

★ **核心指标**：A 级补字的**独立正证据率**
   （补后末字韵部已知 且 与邻句末字不同韵 且 末字不同）
   —— 若这个数明显高于随机基线 ⇒ 补字可信。

★ **同时算「反事实对照」**：把 A 级补字**换成随机字**（同韵部随机替换），
   看正证据率掉多少 ⇒ 量化「补字 vs 乱补」的差距。
════════════════════════════════════════════════════════════════════
口径
  * 比对用简体；显示用繁体
  * 底本韵句：load_v98_verses()
  * 对齐表：line_map12mr.npz
  * 韵部表：rhyme_table.json（tanci_rules.TanciRules）
"""
import os
import re
import sys
import json
import time
import argparse
import collections
import random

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
    """字符级对齐（Needleman-Wunsch：匹配 +2 / 不匹配 -1 / 空位 -1）。"""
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
    ap.add_argument("--out", default=os.path.join(BASE, "logs", "e31_fill_verify.json"))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    t0 = time.time()
    from lhm_align_dp import load_rows
    from lhm_align_line import load_v98_verses
    from tanci_rules import TanciRules

    rules = TanciRules()
    pages = json.load(open(BASE_JSON, encoding="utf-8"))["pages"]
    if a.limit:
        pages = pages[:a.limit]
    rows = load_rows(pages)
    verses = load_v98_verses(verbose=False)
    vtexts = [v[1] for v in verses]

    z = np.load(ALIGN_NPZ, allow_pickle=True)
    row2v = z["row2v"]

    # 底本韵句按 v 号排序的邻居（用于取邻句末字）
    # 邻句 = v-1 / v+1（1998 韵句是全书连续编号）
    n_v = len(vtexts)

    stat = collections.Counter()
    # 末位补字（A 级）才影响韵脚 ⇒ 单独统计
    tail_stat = collections.Counter()
    # 反事实：同韵部随机字替换
    by_rhyme = collections.defaultdict(list)
    for ch, r in rules.char2rhyme.items():
        if isinstance(r, (list, tuple)):
            if r:
                by_rhyme[r[0]].append(ch)
        else:
            by_rhyme[r].append(ch)
    rnd = random.Random(20261031)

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
            stat["no_A"] += 1
            continue
        stat["has_A"] += 1

        # ---- 只看**末位**补字（影响韵脚）----
        tail = len(b_s) - 1
        if tail not in A_pos:
            tail_stat["tail_not_A"] += 1
            continue
        tail_stat["tail_A"] += 1

        # 补后文本
        filled = list(b_s[:tail]) + [b_s[tail]]   # 末位填底本字（= A 级）
        # 邻句末字
        prev_end = vtexts[v - 1][-1] if v > 0 else None
        next_end = vtexts[v + 1][-1] if v + 1 < n_v else None

        def check(endch):
            r = rules.rhyme_of(endch)
            if r is None:
                return "unknown_rhyme", None
            ok = True
            for nb in (prev_end, next_end):
                if nb and nb != endch:
                    rn = rules.rhyme_of(nb)
                    if rn and rn == r:
                        ok = False
            return ("pos" if ok else "neg"), r

        vres, vr = check(b_s[tail])
        tail_stat["verdict_" + vres] += 1
        # 补字前：末位韵部未知（因为该位缺失）
        # 反事实：随机同韵部字
        pool = by_rhyme.get(vr, []) if vr else []
        if pool:
            fake = rnd.choice(pool)
            fres, _ = check(fake)
            tail_stat["counter_" + fres] += 1
        if len(samples) < 60 and ri % 3 == 0:
            samples.append({
                "ri": ri, "v": v,
                "teng": _s2t.convert(txt)[:16],
                "bot": _s2t.convert(vtexts[v])[:16],
                "fill_tail": _s2t.convert(b_s[tail]),
                "prev_end": prev_end, "next_end": next_end,
                "rhyme": vr, "verdict": vres,
            })

    print("=== A 级补字统计 ===")
    for k in sorted(stat):
        print("  %-14s %d" % (k, stat[k]))
    print()
    print("=== 末位 A 级补字（影响韵脚）独立验证 ===")
    for k in sorted(tail_stat):
        print("  %-18s %d" % (k, tail_stat[k]))
    pos = tail_stat["verdict_pos"]
    neg = tail_stat["verdict_neg"]
    unk = tail_stat["verdict_unknown_rhyme"]
    cpos = tail_stat["counter_pos"]
    cneg = tail_stat["counter_neg"]
    cunk = tail_stat["counter_unknown_rhyme"]
    print()
    if pos + neg:
        print("  ★ 正证据率（补字后）：%.2f%%（%d/%d）"
              % (100.0 * pos / (pos + neg), pos, pos + neg))
    if cpos + cneg:
        print("  ★ 反事实（同韵部随机字）正证据率：%.2f%%（%d/%d）"
              % (100.0 * cpos / (cpos + cneg), cpos, cpos + cneg))
    print("  韵部未知（无法判定）：补字后 %d / 反事实 %d" % (unk, cunk))
    print()
    print("--- 样例 ---")
    for s in samples[:20]:
        print("  v=%-7d 誊=%-16s 底=%-16s 补末=%s 邻末=%s/%s 韵=%s → %s"
              % (s["v"], s["teng"], s["bot"], s["fill_tail"],
                 s["prev_end"], s["next_end"], s["rhyme"], s["verdict"]))

    rep = {"stat": dict(stat), "tail_stat": dict(tail_stat), "samples": samples}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print()
    print("耗时 %.1fs → %s" % (time.time() - t0, a.out))


if __name__ == "__main__":
    main()
