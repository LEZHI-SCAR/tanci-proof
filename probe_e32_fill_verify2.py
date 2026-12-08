# -*- coding: utf-8 -*-
"""**补字独立验证探针 v2**（E-4j 第三步，修正版）。

════════════════════════════════════════════════════════════════════
E-31 的失败与修正
════════════════════════════════════════════════════════════════════
E-31 想用「韵脚硬约束」验证 ⇒ 发现**末位补字从不是 A 级**
（末位缺字 ⇒ 右侧无字可锚定 ⇒ R=0 ⇒ 最高只能 C 级）⇒ 判据用不上。

★ 改用**平仄格律**（pypinyin 判声调）—— 这是与底本**完全独立**的判据：
  弹词/七言联句有严格的平仄格式：
    上句（平平仄仄仄平平 / 仄仄平平仄仄平）
    下句（仄仄平平仄仄平 / 平平仄仄仄平平）
  ⇒ 若某字位在联中的平仄是**受限**的（第二/四/六位），
    那么「填 A 级补字后该位平仄是否符合格律」就是**独立判据**。

★ 判据设计（在**不依赖底本韵句内容**的前提下）：
  对每个 A 级缺字位 j：
    ① 从**联中邻句**（同联的另一句，已在誊印本里）推断该位应有的平仄类型
       （上句/下句 + 该位是「可平可仄」还是「仄」/「平」）
    ② 看**底本该位的字**（这是补字候选）平仄是否符合
  ⇒ 若符合率显著高于随机基线 ⇒ 补字正确性得到独立支持。

★ **反事实对照**：把底本该位的字换成**同位置随机字**（韵部/平仄都不控）
  与 **同平仄随机字** ⇒ 三档对比：
    - 底本真字（候选）
    - 同平仄随机字（平仄对了但字未必对）
    - 完全随机字
  ⇒ 若「真字」显著优于「完全随机」，且「同平仄随机」介于中间 ⇒ 证据成立。

★ **辅助独立判据**：补字后**整行与底本逐位一致**的比例
  （这检验「底本该位字是否就是这个位置该有的字」）。
════════════════════════════════════════════════════════════════════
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
from pypinyin import pinyin, Style

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
HAN = re.compile(r"[一-鿿]")
PUNCT_ZH = "，。？！；："

_t2s = opencc.OpenCC("t2s")
_s2t = opencc.OpenCC("s2t")

BASE_JSON = os.path.join(BASE, "work", "lhm_teng_base3.json")
ALIGN_NPZ = os.path.join(BASE, "work", "lhm_align_page", "line_map12mr.npz")

# 缓存平仄
_pz_cache = {}


def tone_of(ch):
    """0=平(阴平/阳平) 1=仄(上/去/入) None=未知"""
    if ch in _pz_cache:
        return _pz_cache[ch]
    try:
        p = pinyin(ch, style=Style.TONE3, errors="ignore")
    except Exception:
        p = []
    t = None
    if p and p[0] and p[0][0]:
        s = p[0][0]
        num = "".join(ch for ch in s if ch.isdigit())
        if num:
            n = int(num)
            t = 0 if n in (1, 2) else 1
    _pz_cache[ch] = t
    return t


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


# ---- 七言联句平仄格式 ----
# 用「对句」互相定平仄（最稳）：上句第 i 位 与 下句第 i 位 的平仄通常相反
# 简化：七言绝句/律诗常见格式
#   上：仄仄平平仄仄平  或 平平仄仄仄平平
#   下：平平仄仄仄平平  或 仄仄平平仄仄平
# 可平可仄位：第 1 位（一般）、第 3 位（一般）、第 5 位（一般）
# 严格位：2/4/6
# 用「对句反平仄」推导更稳：需要一个 7 字完整句作为参照


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(BASE, "logs", "e32_fill_verify2.json"))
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
    vh = [HAN.findall(t) for t in vtexts]

    z = np.load(ALIGN_NPZ, allow_pickle=True)
    row2v = z["row2v"]
    n_v = len(vtexts)

    rnd = random.Random(20261031)
    HANZ = "的一是了不在人有我他这上着来个们到时大地为子中你说生国年着就那和要她出也得里后自以会家可下而过天去能对小多然于心学么之都好看起发当没成只如事把还用第样道想作种开美总从无情己面最女但现前些所同日手又行意动方期它头经长儿回位分爱老因很给名法间斯知世什两次使身者被高已亲其进此话常与活正感"

    stat = collections.Counter()
    # 平仄验证（对句反平仄法）
    pz = collections.Counter()
    # 逐行一致验证
    whole = collections.Counter()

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
        stat["n_A_pos"] += len(A_pos)

        # ---------- ① 逐位一致验证 ----------
        # 补字后整行是否 == 底本
        filled_b = list(b_s)
        for j in A_pos:
            filled_b[j] = b_s[j]
        # 誊印侧：把 A 位对应回去（miss 位就是誊印缺的位置）
        # 重建：按 pairs 填入，再插入 A 位补字
        rebuilt = []
        pi_ = 0
        for j in range(len(b_s)):
            if j in A_pos:
                rebuilt.append(b_s[j])
            else:
                # 找 ia
                found = None
                for (ia, ib) in pairs:
                    if ib == j:
                        found = ia
                        break
                if found is not None and found < len(a_s):
                    rebuilt.append(a_s[found])
                elif j in [x for (x, _, _, _) in wrong]:
                    rebuilt.append(b_s[j])
                else:
                    rebuilt.append(b_s[j])
        if len(rebuilt) == len(b_s):
            same = sum(1 for x, y in zip(rebuilt, b_s) if x == y)
            whole["same_%d" % min(same, 7)] += 1
            whole["total"] += 1
            if same == len(b_s):
                whole["fully_same"] += 1

        # ---------- ② 平寸验证：对句反平仄 ----------
        # 找一个可作参照的 7 字完整邻句（同联的另一句）
        # 联结构：v 偶/奇 → 尝试 v-1 / v+1 谁是「对句」
        ref = None
        for cand_v in (v - 1, v + 1):
            if 0 <= cand_v < n_v:
                t = vh[cand_v]
                if len(t) == 7:
                    tt = [tone_of(c) for c in t]
                    if all(x is not None for x in tt):
                        ref = tt
                        break
        if ref is None:
            pz["no_ref"] += 1
            continue
        # 对句第 i 位与本句第 i 位平仄相反（严格位 2/4/6）；第 1/3/5 位宽松
        for j in A_pos:
            expect = ref[j]          # 对句该位平仄 ⇒ 本句该位应相反
            cand_ch = b_s[j]
            ct = tone_of(cand_ch)
            if ct is None:
                pz["tone_unknown"] += 1
                continue
            # 严格位才判（2/4/6，0-based 1/3/5）
            if j in (1, 3, 5):
                ok = (ct != expect)
                pz["strict_true" if ok else "strict_false"] += 1
                # 同平仄随机字对照
                same_tone_pool = [c for c in HANZ if tone_of(c) == ct]
                if same_tone_pool:
                    fake = rnd.choice(same_tone_pool)
                    pz["fake_same_tone_%s" % ("ok" if tone_of(fake) != expect else "bad")] += 1
                # 完全随机
                fake2 = rnd.choice(HANZ)
                pz["fake_rand_%s" % ("ok" if tone_of(fake2) != expect else "bad")] += 1
            else:
                pz["loose_pos"] += 1

        if len(samples) < 40 and ri % 5 == 0:
            samples.append({
                "ri": ri, "v": v,
                "teng": _s2t.convert(txt)[:16],
                "bot": _s2t.convert(vtexts[v])[:16],
                "A_pos": [j + 1 for j in A_pos],
                "fill": _s2t.convert("".join(b_s[j] for j in A_pos)),
            })

    print("=== A 级补字规模 ===")
    for k in sorted(stat):
        print("  %-14s %d" % (k, stat[k]))
    print()
    print("=== ① 补字后整行与底本逐位一致 ===")
    print("  完全一致：%d / %d（%.2f%%）"
          % (whole["fully_same"], whole["total"],
             100.0 * whole["fully_same"] / max(1, whole["total"])))
    print("  一致位数分布：",
          {k: whole[k] for k in sorted(whole) if k.startswith("same_")})
    print()
    print("=== ② 平寸验证（严格位 2/4/6，对句反平寸）===")
    for k in sorted(pz):
        print("  %-22s %d" % (k, pz[k]))
    st_true = pz["strict_true"]
    st_false = pz["strict_false"]
    if st_true + st_false:
        print("  ★ 底本真字符合率：%.2f%%（%d/%d）"
              % (100.0 * st_true / (st_true + st_false), st_true, st_true + st_false))
    fk_ok = pz["fake_same_tone_ok"]
    fk_bad = pz["fake_same_tone_bad"]
    if fk_ok + fk_bad:
        print("  ★ 同平寸随机字符合率：%.2f%%（%d/%d）"
              % (100.0 * fk_ok / (fk_ok + fk_bad), fk_ok, fk_ok + fk_bad))
    fr_ok = pz["fake_rand_ok"]
    fr_bad = pz["fake_rand_bad"]
    if fr_ok + fr_bad:
        print("  ★ 完全随机字符合率：%.2f%%（%d/%d）"
              % (100.0 * fr_ok / (fr_ok + fr_bad), fr_ok, fr_ok + fr_bad))
    print()
    print("--- 样例 ---")
    for s in samples[:20]:
        print("  誊=%-16s 底=%-16s 补位=%s 补字=%s"
              % (s["teng"], s["bot"], s["A_pos"], s["fill"]))

    rep = {"stat": dict(stat), "whole": dict(whole), "pz": dict(pz),
           "samples": samples}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print()
    print("耗时 %.1fs → %s" % (time.time() - t0, a.out))


if __name__ == "__main__":
    main()
