# -*- coding: utf-8 -*-
"""**从落盘概率生成标点**（E-64 定案策略：域自适应 + 最小落点间距）。

为什么要这一步
--------------
标点探索需要反复试不同策略，而每次重跑模型要 40 分钟。
⇒ `--dump-probs` 把模型概率落盘后，**策略后处理可以零成本反复迭代**。

定案策略（E-64，`probe_tyh_punct_strategies2.py` 的分域评估选出）
--------------------------------------------------------------
| 域 | 判据 | 落点规则 | 依据 |
|---|---|---|---|
| **韵文域** | 7 ≤ 行长 ≤ 35 且 行长 % 7 == 0 | **格律位**上 bp ≥ 0.10 | 唱段按联排版 ⇒ 格律位即联末 |
| **散文域** | 其余 | 自由落点 bp ≥ 0.70 | 散文句界不在 7 的倍数位上 |

外加**落点最小间距 3**（间距不足时保留置信较高者）⇒ 消除碎句。

分域评估结果（韵文行 碎/长 ｜ 散文行 碎/长）：
| 策略 | 韵文行 | 散文行 |
|---|---|---|
| grid（E-60 现行） | 0.00/0.00 | 7.50/**13.28** |
| free(0.7) | **15.69**/0.00 | 10.99/**1.74** |
| **dom2+gap3（定案）** | **0.00/0.00** | 10.99/**1.74** |

用法
----
  python build_tyh_punct_from_probs.py --npz work/tyh_probs_v2.npz \\
      --text work/tyh_dual_byhui_final.txt --out work/tyh_final_punct.txt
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
VERSE_MAX = 35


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
    ap.add_argument("--text", required=True,
                    help="与概率对应的按回文件（行序必须一致）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--th-cand", type=float, default=0.10, help="韵文域格律位阈值")
    ap.add_argument("--th-free", type=float, default=0.70, help="散文域自由落点阈值")
    ap.add_argument("--min-gap", type=int, default=3, help="落点最小间距")
    ap.add_argument("--type-floor", type=float, default=0.40)
    ap.add_argument("--mixed-mode", choices=["none", "grid"], default="none",
                    help="★ E-69：混合域处理。none=现行（超长且7整除的行整体按散文）；"
                         "grid=这类行的**格律位**用 th-mixed-cand 低阈（韵文先验）、"
                         "其余位仍用 th-free（散文句界）")
    ap.add_argument("--th-mixed-cand", type=float, default=None,
                    help="混合域格律位阈值（默认随 --th-cand）")
    ap.add_argument("--report", default=None)
    a = ap.parse_args()

    z = np.load(a.npz, allow_pickle=True)
    TP, BP, VA = z["tp"], z["bp"], z["valid"]
    row_off = z["row_off"]
    lines = [l.rstrip("\n") for l in open(a.text, encoding="utf-8") if l.strip()]
    print("npz 行 %d｜text 行 %d" % (len(row_off) - 1, len(lines)))
    if len(row_off) - 1 != len(lines):
        print("★ 行数不等：概率落盘与文本不匹配（字形回填不改字数，应保持一致）")
        return 2

    out_lines = []
    n_cut = n_flag = 0
    n_verse = n_prose = n_mixed = 0
    pc = collections.Counter()
    segs_short = segs_long = nseg = 0
    conf_all = []

    for i, ln in enumerate(lines):
        if ln.startswith("@@"):
            out_lines.append(ln)          # ★ 分节标记原样保留（不参与标点）
            continue
        s0, s1 = int(row_off[i]), int(row_off[i + 1])
        L = s1 - s0
        n_han = len(HAN.findall(ln))
        is_verse = (7 <= n_han <= VERSE_MAX and n_han % 7 == 0)
        # ★ E-69 混合域：行长 %7==0 且超过韵文上限 ⇒ 行内既有韵文（唱段按联
        #   排版，联末落在 7 倍数位）又可能是散文断行。整体按散文（现行）会让
        #   韵文联末漏断（实测 42 字行 3,800 行 / 格律位漏断 bp≥0.5 有 100 处，
        #   人工读句 4/4 为真漏断）。改为：格律位走低阈，其余位仍走高阈。
        is_mixed = (a.mixed_mode == "grid" and not is_verse
                    and n_han % 7 == 0 and n_han > VERSE_MAX)
        if is_verse:
            n_verse += 1
            C = cand_set(ln)
            keep = [k for k in range(L) if VA[s0 + k] and k in C
                    and BP[s0 + k, 1] >= a.th_cand]
        elif is_mixed:
            n_mixed += 1
            tm = a.th_mixed_cand if a.th_mixed_cand is not None else a.th_cand
            keep = [k for k in range(L) if VA[s0 + k] and (
                ((k + 1) % 7 == 0 and BP[s0 + k, 1] >= tm) or
                ((k + 1) % 7 != 0 and BP[s0 + k, 1] >= a.th_free))]
        else:
            n_prose += 1
            keep = [k for k in range(L) if VA[s0 + k] and BP[s0 + k, 1] >= a.th_free]
        bpv = {k: float(BP[s0 + k, 1]) for k in keep}
        keep = apply_min_gap(keep, bpv, a.min_gap)

        buf = []
        prev = 0
        for k in keep:
            seg = k - prev
            nseg += 1
            if seg < 3:
                segs_short += 1
            if seg > 40:
                segs_long += 1
            prev = k + 1
            gi = s0 + k
            ch = ln[k] if k < len(ln) else ""
            pmax = float(TP[gi, 1:].max())
            cls = LAB[int(TP[gi, 1:].argmax()) + 1]
            buf.append(ch)
            buf.append(cls)
            n_cut += 1
            pc[cls] += 1
            conf_all.append(pmax)
            if pmax < a.type_floor:
                n_flag += 1
        # 行内其余字符
        rest = ln[len(buf) // 2:] if False else None
        # 重建：按字符位置输出
        buf2 = []
        ks = set(keep)
        for k in range(len(ln)):
            buf2.append(ln[k])
            if k in ks:
                gi = s0 + k
                cls = LAB[int(TP[gi, 1:].argmax()) + 1]
                buf2.append(cls)
        seg = len(ln) - prev
        if seg > 0:
            nseg += 1
            if seg < 3:
                segs_short += 1
            if seg > 40:
                segs_long += 1
        out_lines.append("".join(buf2))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for l in out_lines:
            f.write(l + "\n")

    rep = {"npz": a.npz, "text": a.text, "out": a.out,
           "n_lines": len(out_lines), "n_verse": n_verse, "n_mixed": n_mixed, "n_prose": n_prose,
           "n_cuts": n_cut, "cuts_per_line": round(n_cut / max(1, len(out_lines)), 3),
           "punct_dist": {k: "%d(%.2f%%)" % (v, 100.0 * v / max(1, n_cut))
                          for k, v in pc.most_common()},
           "flagged": n_flag, "flag_pct": round(100.0 * n_flag / max(1, n_cut), 2),
           "conf_mean": round(float(np.mean(conf_all)), 4) if conf_all else -1,
           "n_seg": nseg,
           "short_seg_pct": round(100.0 * segs_short / max(1, nseg), 3),
           "long_seg_pct": round(100.0 * segs_long / max(1, nseg), 3),
           "th_cand": a.th_cand, "th_free": a.th_free, "min_gap": a.min_gap}
    rp = a.report or os.path.join(BASE, "logs", "tyh_punct_final.json")
    json.dump(rep, open(rp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n断句 %d（每行 %.2f）｜韵文行 %d / 混合行 %d / 散文行 %d" % (n_cut, n_cut / max(1, len(out_lines)), n_verse, n_mixed, n_prose))
    print("标点分布：%s｜待核 %d（%.2f%%）" % (rep["punct_dist"], n_flag, rep["flag_pct"]))
    print("碎句(<3字) %.2f%%｜长句(>40字) %.2f%%" % (rep["short_seg_pct"], rep["long_seg_pct"]))
    print("  -> %s\n  -> %s" % (a.out, rp))
    return 0


if __name__ == "__main__":
    sys.exit(main())
