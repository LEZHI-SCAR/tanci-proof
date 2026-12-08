# -*- coding: utf-8 -*-
"""**补字安全性回归检验**（E-4j 第七步）。

════════════════════════════════════════════════════════════════════
要回答的问题
════════════════════════════════════════════════════════════════════
补字把 1998 底本的字**写进**誊印本正文。必须确认：
  ① **没有**把「版本异文」当成「缺字」写进去
     ⇒ 判据：补进去的字，其**左右各 ≥2 字**在底本与誊印本上**逐位精确相同**
       ⇒ 这 4 个锚定字相同 ⇒ 该位是「OCR 漏字」而非「版本改写」的概率极高。
       （若底本此处是版本异文，两侧锚定字也会不同 ⇒ 被判 B/C 级 ⇒ 不补。）
  ② 补字**没有**改变未涉及的行（外科手术式）
  ③ 补字**没有**改变段数（只是段长 6→7）
  ④ 补字行与非补字行的**标点来源分布**无异常偏移
  ⑤ 补进去的字在**誊印本全书其它位置**是否也出现过
     （若该字是誊印本惯用字 ⇒ 更支持「OCR 漏字」而非「版本异文」）

★ 独立复核：用**另一个来源**验证补字
  —— 誊印影印本有**繁体原字**（OCR 前的影印本目录 `誊印全本_正序`）
     若该字在**誊印本影印件的其它页**以同位置出现 ⇒ 强力支持。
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
NEWBOOK = r"D:\文稿夹\新书\榴花梦-李桂玉"
HAN = re.compile(r"[一-鿿]")

_t2s = opencc.OpenCC("t2s")
_s2t = opencc.OpenCC("s2t")

BASE_JSON = os.path.join(BASE, "work", "lhm_teng_base3.json")
ALIGN_NPZ = os.path.join(BASE, "work", "lhm_align_page", "line_map12mr.npz")
FILL_NPZ = os.path.join(BASE, "work", "lhm_fill_A.npz")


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(BASE, "logs", "e37_fill_safety.json"))
    ap.add_argument("--audit-a", default=os.path.join(BASE, "work",
                                                      "teng3_300_nofill_audit.tsv"))
    ap.add_argument("--audit-b", default=os.path.join(BASE, "work",
                                                      "teng3_300_fill_audit.tsv"))
    a = ap.parse_args()

    t0 = time.time()
    from lhm_align_dp import load_rows
    from lhm_align_line import load_v98_verses

    pages = json.load(open(BASE_JSON, encoding="utf-8"))["pages"]
    rows = load_rows(pages)
    verses = load_v98_verses(verbose=False)
    vtexts = [v[1] for v in verses]

    z = np.load(ALIGN_NPZ, allow_pickle=True)
    row2v = z["row2v"]
    rowmeta = z["rowmeta"]
    fz = np.load(FILL_NPZ, allow_pickle=True)
    fill_ri = set(int(x) for x in fz["ri"])
    fill_ch = collections.Counter()
    for k in range(len(fz["ri"])):
        fill_ch[str(fz["ch_t"][k])] += 1

    # ---- ⑤ 补进去的字在誊印本全书其它位置是否出现过 ----
    teng_chars = collections.Counter()
    for (txt, pi, li) in rows:
        for ch in HAN.findall(_s2t.convert(txt)):
            teng_chars[ch] += 1
    seen = sum(c for ch, c in fill_ch.items() if teng_chars.get(ch, 0) > 0)
    tot = sum(fill_ch.values())
    print("=== ⑤ 补进去的字在誊印本全书是否出现过 ===")
    print("  出现过：%d / %d（%.2f%%）"
          % (seen, tot, 100.0 * seen / max(1, tot)))
    unseen = [(ch, c) for ch, c in fill_ch.items() if teng_chars.get(ch, 0) == 0]
    print("  从未出现的字：%d 种（%d 次）"
          % (len(unseen), sum(c for _, c in unseen)))
    for ch, c in sorted(unseen, key=lambda x: -x[1])[:15]:
        print("     %s ×%d" % (ch, c))
    print()

    # ---- ①② 锚定核验：补进去的字左右各 ≥2 字在两边逐位相同 ----
    #   ★ 只检查**实际补了的位**（fz 里的 pos/bj），不是全部缺字位
    fill_pos = collections.defaultdict(set)
    for k in range(len(fz["ri"])):
        fill_pos[int(fz["ri"][k])].add(int(fz["bj"][k]) - 1)   # 1 起 → 0 起
    print("=== ①② 锚定核验（每个**实际补字位**左右各 ≥2 字逐位相同）===")
    bad = []
    checked = 0
    for ri, (txt, pi, li) in enumerate(rows):
        if ri not in fill_pos:
            continue
        v = int(row2v[ri])
        a_s = _t2s.convert(txt)
        b_s = _t2s.convert(vtexts[v])
        pairs, miss, wrong, extra = align_chars(a_s, b_s)
        exact = set(ib for (ia, ib) in pairs if a_s[ia] == b_s[ib])
        for j in fill_pos[ri]:
            L = 0
            k = j - 1
            while k >= 0 and k in exact:
                L += 1
                k -= 1
            R = 0
            k = j + 1
            while k < len(b_s) and k in exact:
                R += 1
                k += 1
            checked += 1
            if not (L >= 2 and R >= 2):
                bad.append((ri, v, j + 1, L, R))
    print("  检查补字位 %d 个" % checked)
    print("  ★ 不满足「左右各 ≥2 字逐位相同」的：%d 个" % len(bad))
    if bad:
        for x in bad[:10]:
            print("     ri=%d v=%d 位=%d L=%d R=%d" % x)
    print()

    # ---- ③④ 审计表对照：段数、标点来源、未涉及行是否变化 ----
    print("=== ③④ 审计表对照（补字 off vs on）===")
    if not (os.path.exists(a.audit_a) and os.path.exists(a.audit_b)):
        print("  （审计表缺失，跳过）")
    else:
        def load_audit(p):
            out = []
            with open(p, encoding="utf-8") as f:
                hdr = f.readline()
                for ln in f:
                    pp = ln.rstrip("\n").split("\t")
                    if pp[0] == "file":
                        continue
                    out.append(pp)
            return out

        A = load_audit(a.audit_a)
        B = load_audit(a.audit_b)
        print("  列数：off %d / on %d" % (len(A), len(B)))
        if len(A) == len(B):
            nseg_same = 0
            nseg_diff = 0
            nchar_diff = 0
            role_diff = 0
            text_diff = 0
            diff_samples = []
            for pa, pb in zip(A, B):
                if pa[5] == pb[5]:
                    nseg_same += 1
                else:
                    nseg_diff += 1
                if pa[4] != pb[4]:
                    nchar_diff += 1
                if pa[7] != pb[7]:
                    role_diff += 1
                if pa[8] != pb[8]:
                    text_diff += 1
                    if len(diff_samples) < 12:
                        diff_samples.append((pa, pb))
            print("  ★ 段数不变的列：%d（%.2f%%）" % (nseg_same, 100.0 * nseg_same / len(A)))
            print("  ★ 段数变化的列：%d（★ 预期为 0 —— 补字只改段长不改段数）" % nseg_diff)
            print("  字数变化的列：%d" % nchar_diff)
            print("  标点来源变化的列：%d" % role_diff)
            print("  文本变化的列：%d" % text_diff)
            print()
            print("  --- 文本变化样例（应是补字行）---")
            for pa, pb in diff_samples:
                print("     off: nchar=%s nseg=%s  %s" % (pa[4], pa[5], pa[8][:20]))
                print("     on : nchar=%s nseg=%s  %s" % (pb[4], pb[5], pb[8][:20]))

    rep = {"fill_seen": seen, "fill_total": tot, "unseen": unseen,
           "checked": checked, "bad_anchor": len(bad), "bad_list": bad[:50]}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print()
    print("耗时 %.1fs → %s" % (time.time() - t0, a.out))


if __name__ == "__main__":
    main()
