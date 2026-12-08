# -*- coding: utf-8 -*-
"""《榴花梦》誊印影印本 ↔ 1998 版：**卷内锚链 + 分段线性映射**（原型探针）。

目的
----
上一轮（lhm_teng_align3.py）只做到**卷级**对齐：每卷一个中位偏移。
但弹词是「一列一句、两句一联」的强结构，卷内仍有局部漂移，
卷级偏移无法把 1998 版的标点精确落到誊印本上。

本脚本做**卷内**的精细化：
  1. 在该卷对应的誊印窗口内，用**唯一 6-gram** 抽锚点；
  2. 锚点须**单调**（v98 位置与誊印位置同增）；
  3. 由锚点建立**分段线性映射** f: v98 汉字位 → 誊印汉字位；
  4. 映射 1998 版的标点位置 → 誊印本；
  5. 同时逐位比较两边的字，产出**字词差异**（OCR 讹字）供校记。

用法：
  python lhm_teng_probe.py --vols 1,2,3
"""
import os
import re
import sys
import json
import glob
import argparse
import collections

import opencc

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
VOLS = os.path.join(BASE, "work", "lhm_v98_vols")
HAN = re.compile(r"[一-鿿]")
_t2s = opencc.OpenCC("t2s")
_s2t = opencc.OpenCC("s2t")

PUNCT = "，。？！：；、"


def simp(s):
    return _t2s.convert("".join(HAN.findall(s)))


def trad(s):
    return _s2t.convert(s)


def load_teng():
    """-> (简体字符流, 列边界[(起,止,kind)], 每列原文字符列表)"""
    d = json.load(open(os.path.join(BASE, "work", "lhm_teng_base.json"),
                       encoding="utf-8"))
    parts = []
    spans = []
    coltext = []
    for pg in d["pages"]:
        for t, k in zip(pg["u"], pg["k"]):
            if k != "t":
                continue
            h = "".join(HAN.findall(t))
            if not h:
                continue
            st = len(parts)
            parts.append(simp(t))
            coltext.append(h)
            spans.append((st, st + len(h) - 1, k))
    return "".join(parts), spans, coltext


def load_v98():
    vols = sorted(int(re.search(r"v(\d+)\.txt$", p).group(1))
                  for p in glob.glob(os.path.join(VOLS, "v*.txt")))
    out = []
    for v in vols:
        raw = open(os.path.join(VOLS, "v%03d.txt" % v),
                   encoding="utf-8", errors="replace").read()
        out.append(raw)
    return vols, out


def han_and_punct(raw):
    """-> (简体汉字串, 每个汉字后紧跟的标点 or '')"""
    chars = []
    punct = []
    for ch in raw:
        if HAN.match(ch):
            chars.append(_t2s.convert(ch))
            punct.append("")
        elif ch in PUNCT:
            if punct:
                punct[-1] = ch
    return "".join(chars), punct


def anchors_in_window(v98s, teng, w0, w1, step=10, k=6):
    """在 teng[w0:w1] 内找 v98s 的唯一 6-gram 锚点 -> [(v98i, tengj)]"""
    out = []
    for i in range(0, max(0, len(v98s) - k), step):
        g = v98s[i:i + k]
        p = teng.find(g, w0, w1)
        if p < 0:
            continue
        if teng.find(g, p + 1, w1) >= 0:   # 不唯一 -> 假锚点
            continue
        out.append((i, p))
    return out


def monotone_filter(anchors):
    """保留单调（v98 位与誊印位同增）的一致链。"""
    keep = []
    last_j = -1
    for i, j in anchors:
        if j > last_j:
            keep.append((i, j))
            last_j = j
    return keep


def build_map(anchors, nv98, nteng, w0):
    """分段线性映射：v98 位 -> 誊印位（绝对坐标）。
    返回 f(x) 与每个锚点覆盖的区间。"""
    pts = [(0, w0), (nv98 - 1, nteng - 1)]
    pts.extend(anchors)
    pts = sorted(set(pts))
    return pts


def interp(pts, x):
    """在 pts 上做分段线性插值。"""
    if x <= pts[0][0]:
        return pts[0][1]
    if x >= pts[-1][0]:
        return pts[-1][1]
    lo, hi = 0, len(pts) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if pts[mid][0] <= x:
            lo = mid + 1
        else:
            hi = mid
    x0, y0 = pts[lo - 1]
    x1, y1 = pts[lo]
    if x1 == x0:
        return y1
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vols", default="1,2,3,50,100")
    ap.add_argument("--align", default=os.path.join(BASE, "work",
                                                    "lhm_teng_align.json"))
    ap.add_argument("--show", type=int, default=6)
    args = ap.parse_args()

    print("读取誊印本 ...")
    teng, spans, coltext = load_teng()
    print("  誊印本 %d 字，%d 列" % (len(teng), len(spans)))
    vols, vtexts = load_v98()
    print("1998 版 %d 卷" % len(vols))
    align = json.load(open(args.align, encoding="utf-8"))

    for v in [int(x) for x in args.vols.split(",") if x.strip()]:
        vi = vols.index(v)
        raw = vtexts[vi]
        v98s, v98p = han_and_punct(raw)
        a = align.get(str(v), {})
        off = a.get("teng_off")
        if off is None:
            print("\n卷 %d：未对齐（跳过）" % v)
            continue
        w0 = max(0, off - 400)
        w1 = min(len(teng), off + len(v98s) + 400)
        anc = anchors_in_window(v98s, teng, w0, w1, step=10)
        mono = monotone_filter(anc)
        # 残差：用锚点直接比对的字一致率
        same = sum(1 for i, j in mono if v98s[i] == teng[j])
        print("\n卷 %d：v98 汉字 %d，窗口 [%d,%d)，锚点 %d/%d（单调 %d）"
              % (v, len(v98s), w0, w1, len(anc), len(v98s) // 10, len(mono)))
        print("  锚点字一致率 %.4f" % (same / max(1, len(mono))))
        if len(mono) < 2:
            continue
        # 分段线性映射下的字一致率
        pts = build_map(mono, len(v98s), len(teng), off)
        hit = 0
        tot = 0
        for i in range(len(v98s)):
            j = int(round(interp(pts, i)))
            if 0 <= j < len(teng):
                tot += 1
                if v98s[i] == teng[j]:
                    hit += 1
        print("  映射后字一致率 %.4f（%d/%d）" % (hit / max(1, tot), hit, tot))
        # 标点落点抽样
        npun = sum(1 for p in v98p if p)
        print("  v98 标点数 %d，句界密度 %.2f%%"
              % (npun, 100.0 * npun / max(1, len(v98s))))
        shown = 0
        for i, p in enumerate(v98p):
            if not p:
                continue
            j = int(round(interp(pts, i)))
            if shown < args.show:
                print("    v98@%d[%s] -> 誊@%d  ...%s| %s"
                      % (i, p, j, teng[max(0, j - 8):j + 1],
                         teng[j + 1:j + 9]))
                shown += 1


if __name__ == "__main__":
    main()
