# -*- coding: utf-8 -*-
"""**E-64 策略评估 v2**：加「最小落点间距」与「7 字链」，按韵文/散文分域。

依据
----
分域评估（离线，用落盘概率）：

| 策略 | 韵文行 碎句/长句 | 散文行 碎句/长句 |
|---|---|---|
| grid（现行） | **0.00 / 0.00** ✔ | 7.50 / **13.28** ✘ |
| free(0.7) | **15.55** ✘ / 0.00 | 10.97 / **0.01** ✔ |

⇒ **两者互补**：grid 会把散文切碎并漏掉散文句界；free 会把韵文切碎。
⇒ 组合方案：**最小落点间距约束**（消碎句，基准 1998 真值碎句 0.09%）
  + **7 字链证据**（在**不知道相位**的域里保住联末）。

本脚本在落盘概率上离线扫描这些组合，指标按行型分层。
"""
import argparse
import collections
import json
import os
import re
import sys

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
import lhm_grid_cands_text as GT          # noqa: E402

HAN = re.compile(r"[\u4e00-\u9fff]")
LAB = ["NONE", "，", "。", "？", "！"]


def cand_set(ln):
    cells, _n = GT.cells_of(GT.strip_punct(ln))
    cands, _m = GT.candidates_text(ln, min_verse_len=1)
    out = set()
    for ci in cands:
        hi = GT.to_han_index(cells, ci)
        if hi >= 0:
            out.add(hi)
    return out


def apply_min_gap(keep, bpv, min_gap):
    """落点最小间距：间距不足时**保留置信较高者**。

    ★ E-66 修复：原实现按**置信度顺序**追加落点，却用**位置差**判间距
      ⇒ 比较对象乱序 ⇒ 误删大量落点（散文行 42 字，模型给出 6~7 个高置信位，
      却被压到 2.24 个，密度虚低）。
    ⇒ 正确做法：**按位置**贪心扫描；间距不足时，若当前置信更高则**替换**前一个。
    """
    if not keep or min_gap <= 0:
        return sorted(keep)
    out = []
    for k in sorted(keep):                 # ★ 按位置
        if out and (k - out[-1]) < min_gap:
            if bpv[k] > bpv[out[-1]]:       # 置信更高者胜
                out[-1] = k
            continue
        out.append(k)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    z = np.load(a.npz, allow_pickle=True)
    TP, BP, VA = z["tp"], z["bp"], z["valid"]
    chars = str(z["chars"])
    row_off = z["row_off"]
    lines = [l.rstrip("\n") for l in open(a.text, encoding="utf-8") if l.strip()]
    print("行 %d｜字符 %d" % (len(lines), len(chars)))

    # 格律候选（逐行）
    C = [cand_set(ln) for ln in lines]
    print("格律候选完成｜平均每行 %.1f 个" % (sum(len(c) for c in C) / max(1, len(lines))))

    # 行型：韵文（7 倍数且 7~35 字）/ 散文（>35 字）/ 短行
    kind = []
    for ln in lines:
        n = len(HAN.findall(ln))
        kind.append("verse" if (n >= 7 and n % 7 == 0 and n <= 35)
                    else ("prose" if n > 35 else "short"))

    def evaluate(pick):
        stat = collections.defaultdict(lambda: [0, 0, 0, 0])
        for i, ln in enumerate(lines):
            s0, s1 = int(row_off[i]), int(row_off[i + 1])
            L = s1 - s0
            keep = pick(i, s0, L)
            st = stat[kind[i]]
            prev = 0
            for k in keep:
                seg = k - prev
                st[0] += 1
                if seg < 3:
                    st[1] += 1
                if seg > 40:
                    st[2] += 1
                prev = k + 1
            seg = L - prev
            if seg > 0:
                st[0] += 1
                if seg < 3:
                    st[1] += 1
                if seg > 40:
                    st[2] += 1
        return stat

    def mk(mode, th_cand=0.10, th_high=0.90, th_free=0.70, min_gap=0,
           chain_low=0.30, chain_mid=0.50, chain_min=2):
        # 7 字链（全局流）
        strong = BP[:, 1] >= chain_mid
        weak_all = VA & (BP[:, 1] >= chain_low)
        p1 = np.zeros(len(BP), dtype=bool)
        p1[:-7] = weak_all[:-7] & strong[7:]
        p2 = np.zeros(len(BP), dtype=bool)
        p2[:-14] = p1[:-14] & strong[14:]
        cstrong = np.zeros(len(BP), dtype=bool)
        cstrong[:-14] = p2[:-14]
        cstrong[7:-7] |= p2[:-14]
        cstrong[14:] |= p2[:-14]
        cmid = p1.copy()
        cmid[7:] |= p1[:-7]

        def pick(i, s0, L):
            cc = C[i]
            if mode == "grid":
                keep = [k for k in range(L) if VA[s0 + k] and k in cc
                        and BP[s0 + k, 1] >= th_cand]
            elif mode == "free":
                keep = [k for k in range(L) if VA[s0 + k] and BP[s0 + k, 1] >= th_free]
            elif mode == "mixed":
                keep = [k for k in range(L) if VA[s0 + k] and
                        ((k in cc and BP[s0 + k, 1] >= th_cand) or
                         (k not in cc and BP[s0 + k, 1] >= th_high))]
            elif mode == "chain":
                keep = []
                for k in range(L):
                    gi = s0 + k
                    if not VA[gi]:
                        continue
                    v = BP[gi, 1]
                    if cstrong[gi]:
                        if v >= th_cand:
                            keep.append(k)
                    elif cmid[gi]:
                        if v >= chain_mid:
                            keep.append(k)
                    elif v >= th_high:
                        keep.append(k)
            elif mode in ("dom", "dom2"):
                # ★ 域判别（E-64 定案思路）：
                #   韵文域 = 「行长是 7 的倍数且 7~35 字」（唱段按联排版）
                #           或「行内存在 7 字链」（内容证据兜底，捕捉漏字/衍字的韵文行）
                #   散文域 = 其余（长行、整书页段落）
                #   韵文域 ⇒ grid（格律位硬约束，保住 7 字联末）
                #   散文域 ⇒ free（自由落点，避免格律位过滤掉真句界）
                n = len(HAN.findall(lines[i]))
                is_verse_len = (n >= 7 and n % 7 == 0 and n <= 35)
                n_chain = 0
                for k in range(L):
                    gi = s0 + k
                    if cstrong[gi]:
                        n_chain += 1
                if mode == "dom2":
                    verse_dom = is_verse_len
                else:
                    verse_dom = is_verse_len or n_chain >= chain_min
                if verse_dom:
                    keep = [k for k in range(L) if VA[s0 + k] and k in cc
                            and BP[s0 + k, 1] >= th_cand]
                else:
                    keep = [k for k in range(L) if VA[s0 + k]
                            and BP[s0 + k, 1] >= th_free]
            else:
                keep = []
            if min_gap:
                bpv = {k: float(BP[s0 + k, 1]) for k in keep}
                keep = apply_min_gap(keep, bpv, min_gap)
            return keep
        return pick

    combos = [
        ("grid(现行)", "grid", {}),
        ("grid+gap3", "grid", {"min_gap": 3}),
        ("free0.7+gap3", "free", {"min_gap": 3}),
        ("free0.5+gap3", "free", {"th_free": 0.5, "min_gap": 3}),
        ("mixed(0.1/0.9)+gap3", "mixed", {"min_gap": 3}),
        ("mixed(0.1/0.95)+gap3", "mixed", {"th_high": 0.95, "min_gap": 3}),
        ("chain+gap3", "chain", {"min_gap": 3}),
        ("chain(th_high=0.8)+gap3", "chain", {"th_high": 0.8, "min_gap": 3}),
        ("chain(th_cand=0.3)+gap3", "chain", {"th_cand": 0.3, "min_gap": 3}),
        ("chain(th_high=0.95)+gap3", "chain", {"th_high": 0.95, "min_gap": 3}),
        ("dom+gap3", "dom", {"min_gap": 3}),
        ("dom+gap2", "dom", {"min_gap": 2}),
        ("dom(nogap)", "dom", {}),
        ("dom(th_free=0.6)+gap3", "dom", {"th_free": 0.6, "min_gap": 3}),
        ("dom(th_free=0.8)+gap3", "dom", {"th_free": 0.8, "min_gap": 3}),
        ("dom2(纯长度)+gap3", "dom2", {"min_gap": 3}),
        ("dom2+gap3,th_free=0.5", "dom2", {"th_free": 0.5, "min_gap": 3}),
        ("dom2+gap3,th_free=0.6", "dom2", {"th_free": 0.6, "min_gap": 3}),
        ("dom(chain_min=6)+gap3", "dom2", {"chain_min": 6, "min_gap": 3}),
        ("dom(chain_min=4)+gap3", "dom2", {"chain_min": 4, "min_gap": 3}),
    ]
    print("\n%-30s %-18s %-18s %-18s" % ("策略", "韵文行 碎/长", "散文行 碎/长", "短行 碎/长"))
    for name, mode, kw in combos:
        st = evaluate(mk(mode, **kw))
        out = []
        for k in ("verse", "prose", "short"):
            v = st[k]
            out.append("%6.2f/%6.2f" % (100.0 * v[1] / max(1, v[0]),
                                        100.0 * v[2] / max(1, v[0])))
        print("%-30s %-18s %-18s %-18s" % (name, out[0], out[1], out[2]))


if __name__ == "__main__":
    main()
