# -*- coding: utf-8 -*-
"""**E-64 离线策略扫描**：用落盘概率比较《天雨花》标点生产策略。

背景
----
《天雨花》双源成品首版质检未过：
  标点密度 4.99%（偏低）、长句(>40字)占比 11.15%、碎句率 9.94%。
⇒ 根因：E-60 的 **grid 模式只保留格律位上的落点**，
  而《天雨花》正文有大量**散文**（白话小说的道白），
  其真句界**不在 7 的倍数位上** ⇒ 被门限整个丢掉。

但 1998《榴花梦》上的真值评测显示「grid + 非格律高阈值」**不优于**纯 grid
（开发集 0.9786~0.9800 vs 0.9809；验证集 0.9908~0.9915 vs 0.9919）
—— 因为 1998 **几乎全是韵文**，非格律位上的落点基本是噪声。
⇒ **两本书的域不同，结论不可互相照搬**（本项目第三次「域前提」陷阱）。

本脚本在**天雨花自己的概率**上离线扫描策略，指标为**可读性代理**：
  标点密度 / 碎句率（<3字）/ 长句率（>40字）/ 落点总数
并输出**同一批行**的多策略对照，供人工读句判定。

用法
----
  python probe_tyh_punct_strategies.py --npz work/tyh_probs_v2.npz \\
      --text work/tyh_dual_byhui_v2.txt --out logs/tyh_strategy_scan.txt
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
PUNCT = "，。？！；：、"
LAB = ["NONE", "，", "。", "？", "！"]


def grid_positions(line):
    """E-60 text 模式同口径的格律候选汉字下标集合。"""
    cells, _n = GT.cells_of(GT.strip_punct(line))
    cands, _meta = GT.candidates_text(line, min_verse_len=1)
    out = set()
    for ci in cands:
        hi = GT.to_han_index(cells, ci)
        if hi >= 0:
            out.add(hi)
    return out


def row_metrics(punct_line):
    """一行标点后的可读性指标。"""
    n_han = 0
    runs = []
    cur = 0
    n_p = 0
    for ch in punct_line:
        if HAN.match(ch):
            n_han += 1
            cur += 1
        elif ch in PUNCT:
            n_p += 1
            if cur < 3:
                runs.append(cur)
            else:
                runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    return n_han, n_p, runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--sample-rows", type=int, default=40)
    ap.add_argument("--row-min", type=int, default=200)
    a = ap.parse_args()

    z = np.load(a.npz, allow_pickle=True)
    TP, BP, VA = z["tp"], z["bp"], z["valid"]
    chars = str(z["chars"])
    row_off = z["row_off"]
    lines = [l.rstrip("\n") for l in open(a.text, encoding="utf-8") if l.strip()]
    print("行 %d｜字符 %d｜概率 %d" % (len(lines), len(chars), len(TP)))

    # ---- 每行的格律候选位（与 E-60 同口径）----
    n = len(lines)
    cand_sets = []
    for i, ln in enumerate(lines):
        cand_sets.append(grid_positions(ln))
        if i % 3000 == 0:
            print("  格律候选 %d/%d" % (i, n), flush=True)
    print("格律候选完成｜平均每行 %.1f 个" % (sum(len(c) for c in cand_sets) / max(1, n)))

    def build(strategy, th_cand=0.10, th_high=0.80, th_free=0.50,
              adapt_thresh=0.5):
        out = []
        stats = collections.Counter()
        for i, ln in enumerate(lines):
            s0, s1 = int(row_off[i]), int(row_off[i + 1])
            C = cand_sets[i]
            free = [k for k in range(s1 - s0)
                    if VA[s0 + k] and BP[s0 + k, 1] >= th_free]
            if strategy == "grid":
                keep = [k for k in range(s1 - s0)
                        if VA[s0 + k] and k in C and BP[s0 + k, 1] >= th_cand]
            elif strategy == "free":
                keep = free
            elif strategy == "mixed":
                keep = [k for k in range(s1 - s0)
                        if VA[s0 + k] and
                        ((k in C and BP[s0 + k, 1] >= th_cand) or
                         (k not in C and BP[s0 + k, 1] >= th_high))]
            elif strategy == "adapt":
                # 域自适应：格律吻合度高 ⇒ grid；低 ⇒ free(高阈)
                if free:
                    cov = len([k for k in free if k in C]) / float(len(free))
                else:
                    cov = 0.0
                if cov >= adapt_thresh:
                    keep = [k for k in range(s1 - s0)
                            if VA[s0 + k] and k in C and BP[s0 + k, 1] >= th_cand]
                    stats["grid域"] += 1
                else:
                    keep = [k for k in range(s1 - s0)
                            if VA[s0 + k] and BP[s0 + k, 1] >= th_high]
                    stats["free域"] += 1
            else:
                keep = []
            buf = []
            for k in range(s1 - s0):
                gi = s0 + k
                buf.append(chars[gi])
                if k in keep:
                    buf.append(LAB[int(TP[gi, 1:].argmax()) + 1])
            out.append("".join(buf))
        return out, stats

    results = {}
    strategies = [("grid", dict(th_cand=0.10)),
                  ("free", dict(th_free=0.50)),
                  ("free", dict(th_free=0.70)),
                  ("mixed", dict(th_cand=0.10, th_high=0.90)),
                  ("mixed", dict(th_cand=0.10, th_high=0.95)),
                  ("adapt", dict(th_cand=0.10, th_high=0.80, adapt_thresh=0.40)),
                  ("adapt", dict(th_cand=0.10, th_high=0.80, adapt_thresh=0.55)),
                  ("adapt", dict(th_cand=0.10, th_high=0.90, adapt_thresh=0.40))]
    print("\n═══ 策略扫描（可读性代理指标）═══")
    print("%-34s %7s %8s %8s %8s %8s" % ("策略", "落点/行", "密度%", "碎句%", "长句%", "段长中位"))
    for name, kw in strategies:
        out, st = build(name, **kw)
        tot_han = tot_p = 0
        short = nseg = long = nrun = 0
        seglens = []
        for ln in out:
            nh, npu, runs = row_metrics(ln)
            tot_han += nh
            tot_p += npu
            for r in runs:
                nrun += 1
                seglens.append(r)
                if r < 3:
                    short += 1
                if r > 40:
                    long += 1
            nseg += npu
        key = "%s %s" % (name, ",".join("%s=%s" % kv for kv in kw.items()))
        results[key] = out
        print("%-34s %7.2f %8.2f %8.2f %8.2f %8.0f"
              % (key, tot_p / max(1, n), 100.0 * tot_p / max(1, tot_han + tot_p),
                 100.0 * short / max(1, nseg), 100.0 * long / max(1, nrun),
                 float(np.median(seglens)) if seglens else 0))

    # ---- 人工读句对照（同一批行）----
    if a.out:
        keys = list(results.keys())
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            f.write("《天雨花》标点策略对照（同一批行）\n")
            f.write("=" * 60 + "\n")
            shown = 0
            for i, ln in enumerate(lines):
                if len(HAN.findall(ln)) < a.row_min:
                    continue
                shown += 1
                if shown > a.sample_rows:
                    break
                f.write("\n【第%d行】原文：%s\n" % (i, ln[:90]))
                for k in keys:
                    f.write("   %-30s %s\n" % (k, results[k][i][:110]))
        print("\n读句对照：%s" % a.out)
    json.dump({k: {"ok": True} for k in results},
              open(os.path.join(BASE, "logs", "tyh_strategy_scan.json"),
                   "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
