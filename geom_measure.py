"""纯几何测量：统计留白分组的长度分布（不依赖 OCR 文本）。

每栏 = 一条水平墨迹带（旋转后）。带内墨迹段 = 单字簇。
相邻字簇之间的间隙呈双峰：小间隙(字距) vs 大间隙(句读留白)。
本脚本用双峰阈值切分，统计每组含多少个「字簇」，得到原书句读单元的字数分布。
"""
import os, sys, json
from collections import Counter
import numpy as np
import cv2
import pypdfium2 as pdfium

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PDF = r"D:\文稿夹\新书\繡像筆生花-邱心如.pdf"
CONF_SCALE = 2.4
WORK_SCALE = 4.0


def ink_runs(prof):
    runs = []
    inrun = False
    for i, v in enumerate(prof):
        if v > 0 and not inrun:
            s = i; inrun = True
        elif v == 0 and inrun:
            runs.append((s, i)); inrun = False
    if inrun:
        runs.append((s, len(prof)))
    return runs


def bimodal_threshold(gaps, min_gap=10):
    """双峰阈值：小间隙众数 * 倍率，与大间隙众数比较取折中。"""
    g = np.array([x for x in gaps if x > 0], dtype=float)
    if len(g) < 4:
        return max(min_gap, float(np.median(g)) * 2.0)
    small = g[g <= np.percentile(g, 60)]
    large = g[g > np.percentile(g, 60)]
    if len(large) == 0:
        return max(min_gap, float(np.median(g)) * 2.0)
    s_med = float(np.median(small))
    l_med = float(np.median(large))
    thr = (s_med + l_med) / 2
    # 若两峰分离度不足，退回 s_med*2.2
    if l_med < s_med * 1.6:
        thr = s_med * 2.2
    return max(min_gap, thr)


def measure_page(page_no, k=None):
    pdf = pdfium.PdfDocument(PDF)
    pil = pdf[page_no - 1].render(scale=WORK_SCALE).to_pil().convert("L")
    rot = np.array(pil.rotate(90, expand=True))
    H, W = rot.shape
    kk = WORK_SCALE / CONF_SCALE
    cf = os.path.join(BASE, "ocr_conf", f"p{page_no:04d}.json")
    if not os.path.exists(cf):
        return None
    d = json.load(open(cf, encoding="utf-8"))
    groups = []
    for it in d["items"]:
        text = it.get("text", "")
        if len(text) < 6:
            continue
        x0 = max(0, int(it["rx0"] * kk)); x1 = min(W, int(it["rx1"] * kk))
        y0 = max(0, int(it["ry0"] * kk)); y1 = min(H, int(it["ry1"] * kk))
        if x1 - x0 < 30 or y1 - y0 < 5:
            continue
        strip = rot[y0:y1, x0:x1]
        prof = (strip < 150).sum(axis=0)
        runs = ink_runs(prof)
        if len(runs) < 3:
            continue
        gaps = [runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)]
        thr = bimodal_threshold(gaps)
        # 切分
        segs = []
        st = 0
        for i, g in enumerate(gaps):
            if g >= thr:
                segs.append((st, i + 1))
                st = i + 1
        segs.append((st, len(runs)))
        for a, b in segs:
            n = b - a
            if n > 0:
                groups.append(n)
    return groups


def main():
    pages = [int(x) for x in sys.argv[1:]] or list(range(100, 120))
    lens = Counter()
    tot = 0
    for p in pages:
        g = measure_page(p)
        if not g:
            continue
        lens.update(g); tot += len(g)
    print(f"样本组数 {tot}")
    print("分组长度分布 (字簇数) top25:")
    for k, v in lens.most_common(25):
        print(f"   {k:3d} 字簇 : {v:5d}  ({v/tot*100:.1f}%)")
    # 只看 >=3 字的
    big = Counter({k: v for k, v in lens.items() if k >= 3})
    tb = sum(big.values())
    print(f"\n>=3 字的组共 {tb}，占 {tb/tot*100:.1f}%")
    for k, v in sorted(big.items(), key=lambda x: -x[1])[:20]:
        print(f"   {k:3d} : {v:5d} ({v/tb*100:.1f}%)")


if __name__ == "__main__":
    main()
