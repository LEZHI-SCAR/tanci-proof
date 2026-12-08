# -*- coding: utf-8 -*-
"""金魚緣行级 v0 → v1 重拼装（路线 C 采纳方案，零重识别）。

依据 probe_c_jinyuan_layout.py 5 页探针结论：
  - det 行框按 cx 聚类成栏 + 栏内按 cy 排序，修复 v0「同栏分裂段被相邻栏
    片段穿插」的乱序（可读性明显更优，识别字符零变化）；
  - 每栏拉直重识别（C2）掉字 ~9% ⇒ 不采纳。
  - v1 教训：阈值 0.5*w_med 会被整页歪斜撑爆（p0200/p0400 塌缩成 1/5 栏）
    ⇒ 改自适应：cx 间隙 2-means 分双峰，阈取两簇中点，钳位 [40,80]。

输入：books/jinyuan_ms/ocr_row/pNNNN.json（不重跑 OCR）
输出：work/jinyuan_ms_text_v1.txt（格式与 v0 相同：◇P0001◇ 一页一行）
统计：work/jinyuan_ms_assemble_v1_stats.json
"""
import json
import os
import re
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
OCR = os.path.join(BASE, "books", "jinyuan_ms", "ocr_row")
OUT_TXT = os.path.join(BASE, "work", "jinyuan_ms_text_v1.txt")
OUT_STATS = os.path.join(BASE, "work", "jinyuan_ms_assemble_v1_stats.json")
V0_TXT = os.path.join(BASE, "work", "jinyuan_ms_text.txt")

HAN = re.compile(r"[\u3400-\u9fff]")


def adaptive_thr(cxs):
    """cx 间隙双峰自适应阈：2-means 取簇中点，钳位 [40,80]；数据不足退 60。"""
    xs = np.sort(cxs)
    if len(xs) < 3:
        return 60.0
    g = np.diff(xs)
    if len(g) < 4:
        return 60.0
    lo, hi = float(g.min()), float(g.max())
    c1, c2 = lo, hi
    for _ in range(20):
        m1 = g[np.abs(g - c1) <= np.abs(g - c2)]
        m2 = g[np.abs(g - c1) > np.abs(g - c2)]
        if len(m1) == 0 or len(m2) == 0:
            break
        n1, n2 = float(m1.mean()), float(m2.mean())
        if abs(n1 - c1) < 1e-6 and abs(n2 - c2) < 1e-6:
            break
        c1, c2 = n1, n2
    thr = (c1 + c2) / 2.0
    return float(min(80.0, max(40.0, thr)))


def cluster_page(items):
    """返回列序文本列表。竖框聚类成栏；横框(h<w)独立段按 cx 插序。"""
    vert, horiz = [], []
    for it in items:
        w = it["x1"] - it["x0"]
        h = it["y1"] - it["y0"]
        (horiz if h < w * 0.8 else vert).append(it)
    cols = []
    if vert:
        thr = adaptive_thr([v["cx"] for v in vert])
        vert.sort(key=lambda d: d["cx"])
        cur = [vert[0]]
        for d in vert[1:]:
            if d["cx"] - cur[-1]["cx"] > thr:
                cols.append(cur)
                cur = [d]
            else:
                cur.append(d)
        cols.append(cur)
    out = []
    for c in cols:
        c.sort(key=lambda d: d["cy"])
        out.append((float(np.mean([d["cx"] for d in c])),
                    "".join(d["text"] for d in c)))
    for hseg in horiz:
        out.append((hseg["cx"], hseg["text"]))
    out.sort(key=lambda t: -t[0])  # 栏右→左
    return [t for _, t in out]


def main():
    lines, stats = [], dict(pages=0, hanzi=0, empty=0, err=0, items=0)
    diffs = 0
    # v0 文本行用于逐页对比
    v0_lines = {}
    if os.path.exists(V0_TXT):
        for ln in open(V0_TXT, encoding="utf-8"):
            m = re.match(r"◇P(\d+)◇\s*(.*)", ln)
            if m:
                v0_lines[int(m.group(1))] = m.group(2).strip()
    files = sorted(f for f in os.listdir(OCR) if re.match(r"p\d+\.json$", f))
    for f in files:
        g1 = int(f[1:5])
        try:
            d = json.load(open(os.path.join(OCR, f), encoding="utf-8"))
            texts = cluster_page(d["items"])
            txt = "".join(texts)
        except Exception as e:
            stats["err"] += 1
            print("!! p%d %s" % (g1, e), flush=True)
            continue
        stats["pages"] += 1
        stats["items"] += len(d["items"])
        nh = len(HAN.findall(txt))
        stats["hanzi"] += nh
        if nh < 8:
            stats["empty"] += 1
        lines.append("◇P%04d◇ %s" % (g1, txt))
        if g1 in v0_lines and v0_lines[g1] != txt:
            diffs += 1
    with open(OUT_TXT, "w", encoding="utf-8") as fo:
        fo.write("\n".join(lines) + "\n")
    stats["pages_reordered_vs_v0"] = diffs
    stats["v0_hanzi"] = sum(len(HAN.findall(t)) for t in v0_lines.values())
    json.dump(stats, open(OUT_STATS, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
