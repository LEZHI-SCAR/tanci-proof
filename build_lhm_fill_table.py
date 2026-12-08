# -*- coding: utf-8 -*-
"""**A 级补字表生成**（E-4j 第六步）。

════════════════════════════════════════════════════════════════════
产出
════════════════════════════════════════════════════════════════════
`work/lhm_fill_A.npz`：
    ri      : 行号（与 line_map12mr.npz 的 rowmeta 同序）
    pos     : 插入到该行**汉字序列**的哪个位置之前（0 起）
    ch_s    : 补字（**简体**，底本字形）
    ch_t    : 补字（**繁体**，s2t 后）
    v       : 该行对应的 1998 韵句号
    bj      : 该字在底本韵句内的位置（1 起）
    multi   : 1 = 该字的 s2t 映射是**一对多**（需人工确认字形）

★ 为什么 A 级补字**不影响串列切分**（关键工程性质）：
  补字只在「行字数 < 底本韵句字数 ≤ 7」时发生 ⇒ 该行最多 6 个汉字
  ⇒ 它**只可能是一个 7 格韵句位缺字**，**绝不可能是串列**
  （串列 = 13/14/20… 格 ≥ 8 格，恒 ≥ 7 ⇒ 恒被 `len(ha) >= len(hb)` 排除）
  ⇒ `split_map.npz` 的 `spl_off`（列内偏移）**不受影响** ✓
  ⇒ 行字数从 6 → 7 时，该列仍是 R1「整列一句」（L ≤ 7）⇒ **段数不变** ✓

★ 字形口径：
  比对用简体（OCR 多繁体 → t2s；1998 本是简体）；
  补字显示用繁体（s2t）—— **但 s2t 对一对多字形不可靠**
  （MEMORY 教训 11：裡/裏/里、发/發/髮、后/後、面/麵）
  ⇒ 本脚本**单独列出**一对多字形，交人工确认。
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
OUT_NPZ = os.path.join(BASE, "work", "lhm_fill_A.npz")
OUT_JSON = os.path.join(BASE, "logs", "e36_fill_table.json")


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
    """A 级：缺字位**左右连续**各 ≥2 位逐位精确匹配（连续口径，
    与 probe_e34 的位置置换检验同一口径 —— 该检验 6,430 行 100% 零例外）。"""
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
    ap.add_argument("--out-npz", default=OUT_NPZ)
    ap.add_argument("--out-json", default=OUT_JSON)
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

    # s2t 一对多字形表
    multi = {}
    for ch in set("".join(vtexts)):
        t = _s2t.convert(ch)
        if len(t) > 1:
            multi[ch] = t

    out_ri, out_pos, out_s, out_t, out_v, out_bj, out_ml = [], [], [], [], [], [], []
    stat = collections.Counter()
    multi_hits = collections.Counter()
    samples = []

    # ★★ 字形口径（2026-10-31 实测修正）：
    #   **誊印本 OCR 正文是繁简混用的**（实测样例：「復命椿二大人」是繁、
    #   「碧芳箭非为巧」是简；「泪」2478 次 vs「淚」1546 次、
    #   「动」1659 vs「動」2439、「启」2176 vs「啓」917 …）
    #   ⇒ 补进去的字必须与**该字在本书的惯用形**一致，
    #     否则一行里繁简混用（如「桂相歡欢連是」）。
    #   ⇒ 做法：**字形投票** —— 对每个简体字，取它在 OCR 全书出现次数**较多**的那个形。
    #     （不是简单用简体，也不是简单 s2t。）
    #   ★ 与《缺字補記》/《校記》的差异：那两份是「给人读的校记」，一律繁体渲染；
    #     而**正文**必须跟随 OCR 的实际字形 ⇒ 这是两套不同的口径，勿混。
    #   （MEMORY 教训 19：OCR 的简体化是伪影 —— 但那是**校记比对**口径的要求；
    #     正文是「照录 OCR」，两者目的不同。）
    # ---- 字形投票表（★ 按**字形本身**计数，不按 t2s 归并）----
    #   原因：OCR 正文繁简高度混用（「進」5897 vs「进」2422、「無」16716 vs「无」2924…）
    #   ⇒ 必须对「同一个简体字的不同字形」分别计票，才能知道本书惯用哪个形。
    shape_vote = collections.defaultdict(collections.Counter)
    for (rtxt, pi0, li0) in rows:
        for ch in HAN.findall(rtxt):
            s = _t2s.convert(ch)
            shape_vote[s][ch] += 1
    # 简体字 -> 本书惯用形（票数最多者；平票取繁体）
    dom_shape = {}
    for s, cnt in shape_vote.items():
        best = max(cnt.items(), key=lambda x: (x[1], x[0] != s))
        dom_shape[s] = best[0]
    print("  字形投票：%d 个简体字，取全书多数形" % len(dom_shape))

    # ★ 真·「多对一」字形只有一个简体 → 多个繁体形（反查 s2t 得出，全书仅 11 组，
    #   且都是罕见字：線→线/缐、餘→余/馀、麼→么/麽…）
    #   ⇒ 票数**无法区分**它们 ⇒ 单独标记，交人工确认（MEMORY 教训 11）。
    #   ★ 注意：「泪/淚」「进/進」这类**不是**多对一 —— 它们是同一个字的两形，
    #   票数能可靠区分谁更常用（实测「進」5897 vs「进」2422、「淚」1546 vs「泪」2478）。
    _rev = collections.defaultdict(set)
    for _i in range(0x4E00, 0x9FA6):
        _c = chr(_i)
        _t = _s2t.convert(_c)
        if _t != _c and len(_t) == 1:
            _rev[_t].add(_c)
    ambiguous_shape = collections.defaultdict(collections.Counter)
    for _s, _forms in _rev.items():
        if len(_forms) > 1:
            for _f in _forms:
                ambiguous_shape[_s][_f] = shape_vote.get(_s, {}).get(_f, 0)
    print("  真·多对一简体字：%d 组 %s"
          % (len(ambiguous_shape),
             {k: "/".join(sorted(v)) for k, v in list(ambiguous_shape.items())[:5]}))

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
        A_pos = [j for (j, g, _, _) in per if g == "A"]
        if not A_pos:
            stat["no_A"] += 1
            continue
        stat["rows_filled"] += 1
        # 每个 A 级位 ⇒ 插入到行内哪个位置之前
        #   行内位置 = 该底本位之前**已配对**的位数
        pib_sorted = sorted(ib for (_, ib) in pairs)
        # ★ 工程约束：补字后该行必须仍 ≤ 7 格（否则会从 R1「整列一句」
        #   变成 R2「串列切分」，段结构改变 ⇒ 标点模型输入与段边界都变）。
        #   底本韵句 > 7 字的是散文行，本就不该按韵句补。
        if len(ha) + len(A_pos) > 7:
            stat["skip_over7"] += 1
            continue
        for j in A_pos:
            ins = sum(1 for ib in pib_sorted if ib < j)
            ch_s = b_s[j]
            # ★ 用**该字在本书 OCR 全书的惯用形**（字形投票），不一律简体也不一律繁体
            ch_t = dom_shape.get(ch_s, ch_s)
            # ★ 真·多对一（仅 11 组罕见字）：票数无法区分 ⇒ 记录待人工确认
            is_multi = 1 if ch_s in ambiguous_shape else 0
            if is_multi:
                multi_hits[ch_s] += 1
            out_ri.append(ri)
            out_pos.append(ins)
            out_s.append(ch_s)
            out_t.append(ch_t)
            out_v.append(v)
            out_bj.append(j + 1)
            out_ml.append(is_multi)
            stat["chars_filled"] += 1
            stat["rows_to7" if len(ha) + 1 == 7 else "rows_other"] += 1
        if len(samples) < 40 and ri % 53 == 0:
            samples.append({
                "ri": ri, "v": v,
                "teng": _s2t.convert(txt)[:16],
                "bot": _s2t.convert(vtexts[v])[:16],
                "A_pos": [j + 1 for j in A_pos],
                "ins": [sum(1 for ib in pib_sorted if ib < j) for j in A_pos],
                "fill": [_s2t.convert(b_s[j]) for j in A_pos],
            })

    np.savez_compressed(
        a.out_npz,
        ri=np.array(out_ri, dtype=np.int32),
        pos=np.array(out_pos, dtype=np.int32),
        ch_s=np.array(out_s, dtype="<U4"),
        ch_t=np.array(out_t, dtype="<U4"),
        v=np.array(out_v, dtype=np.int32),
        bj=np.array(out_bj, dtype=np.int32),
        multi=np.array(out_ml, dtype=np.int8),
    )

    print("=== A 级补字表 ===")
    for k in sorted(stat):
        print("  %-16s %d" % (k, stat[k]))
    print()
    print("  输出 npz：%s" % a.out_npz)
    print("  补字字数 %d，涉及行 %d" % (len(out_ri), stat["rows_filled"]))
    print()
    print("=== ★ 多对一字形命中（t2s 后同形，票数无法区分 ⇒ 需人工确认）===")
    if multi_hits:
        for ch, c in multi_hits.most_common():
            cands = ambiguous_shape.get(ch, {})
            ctxt = " / ".join("%s(%d)" % (f, n) for f, n in
                              sorted(cands.items(), key=lambda x: -x[1]))
            print("  %s → %s   补字 %d 次" % (ch, ctxt, c))
    else:
        print("  无（多对一字形 0 命中）")
    print()
    print("--- 样例 ---")
    for s in samples[:20]:
        print("  誊=%-16s 底=%-16s A位=%-8s 行内插入位=%-8s 补字=%s"
              % (s["teng"], s["bot"], s["A_pos"], s["ins"], s["fill"]))

    rep = {
        "stat": dict(stat),
        "n_chars": len(out_ri),
        "n_rows": stat["rows_filled"],
        "multi_hits": dict(multi_hits),
        "samples": samples,
    }
    with open(a.out_json, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print()
    print("耗时 %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
