"""关键突破尝试：原书留白断句提取。

发现：栏条带的墨迹空隙呈双峰分布 —— 字内空隙中位仅 4px，
而少数位置存在 43~48px 的大空隙，这正是原书「留白断句」的位置。

做法：
  1. 用 OCR 栏框裁出条带
  2. 沿长轴做墨迹投影，得到墨迹段（run）
  3. 把 OCR 识别出的字符序列动态规划对齐到墨迹段（允许 1 段对应多字或 1 字对应多段）
  4. 找出大空隙落在哪个字符边界 → 原书句读位置
"""
import os, sys, json, re
import numpy as np
import cv2
import pypdfium2 as pdfium

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PDF = r"D:\文稿夹\新书\繡像筆生花-邱心如.pdf"
CONF_SCALE = 2.4
WORK_SCALE = 4.0
HAN = re.compile(r"[\u3400-\u9fff]")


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


def align_chars_to_runs(text, runs, gap_thresh=18):
    """把 text 的字符对齐到墨迹段。返回每字符的 (run_start_idx, run_end_idx) 与字符边界处的间隙。

    用 DP：字符序列切分为若干连续段，每段覆盖 >=1 个 run。
    代价：段数与 run 数差异惩罚 + 段宽一致性。
    """
    n_ch = len(text)
    n_run = len(runs)
    # 允许 run 被"字"瓜分：把 runs 合并成 n_ch 组
    # DP: f[i][j] = 用 i..j-1 个 run 组成第 i 个字的最小代价
    INF = float("inf")
    # 期望每字占 avg 个 run
    avg = n_run / max(1, n_ch)
    f = [[INF] * (n_run + 1) for _ in range(n_ch + 1)]
    bk = [[-1] * (n_run + 1) for _ in range(n_ch + 1)]
    f[0][0] = 0.0
    for i in range(n_ch):
        for j in range(n_run):
            if f[i][j] == INF:
                continue
            # 第 i 个字覆盖 run j..j+k-1
            for k in range(1, n_run - j + 1):
                wid = runs[j + k - 1][1] - runs[j][0]
                cost = f[i][j] + abs(k - avg) * 1.2
                # 宽字符惩罚
                if wid > avg * 2.6:
                    cost += (wid - avg * 2.6) / 40.0
                if cost < f[i + 1][j + k]:
                    f[i + 1][j + k] = cost
                    bk[i + 1][j + k] = j
    # 回溯
    if f[n_ch][n_run] == INF:
        # 放宽：允许末尾 run 用不完
        best_j = min(range(n_run + 1), key=lambda j: f[n_ch][j])
        j = best_j
    else:
        j = n_run
    groups = []
    i = n_ch
    while i > 0:
        pj = bk[i][j]
        groups.append((pj, j))
        j = pj
        i -= 1
    groups.reverse()
    # 每个字后的间隙 = 该字最后 run 的结束 到 下一个字第一 run 的开始
    gaps = []
    for gi in range(len(groups) - 1):
        r0, r1 = groups[gi]
        r2, r3 = groups[gi + 1]
        g = runs[r2][0] - runs[r1 - 1][1] if r1 - 1 < len(runs) and r2 < len(runs) else 0
        gaps.append((g, gi))
    return groups, gaps


def page_lines(page_no):
    pdf = pdfium.PdfDocument(PDF)
    pil = pdf[page_no - 1].render(scale=WORK_SCALE).to_pil().convert("L")
    rot = np.array(pil.rotate(90, expand=True))
    H, W = rot.shape
    d = json.load(open(os.path.join(BASE, "ocr_conf", f"p{page_no:04d}.json"), encoding="utf-8"))
    k = WORK_SCALE / CONF_SCALE
    res = []
    for it in d["items"]:
        x0 = max(0, int(it["rx0"] * k)); x1 = min(W, int(it["rx1"] * k))
        y0 = max(0, int(it["ry0"] * k)); y1 = min(H, int(it["ry1"] * k))
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        strip = rot[y0:y1, x0:x1]
        if strip.shape[1] >= strip.shape[0]:
            prof = (strip < 150).sum(axis=0)
        else:
            prof = (strip < 150).sum(axis=1)
        runs = ink_runs(prof)
        if not runs:
            continue
        res.append((it, strip, prof, runs))
    return res


def main():
    pages = [int(x) for x in sys.argv[1:]] or [100]
    gap_thresh = 18
    for p in pages:
        print(f"\n{'='*70}\nPAGE {p}")
        for idx, (it, strip, prof, runs) in enumerate(page_lines(p)[:4]):
            text = it["text"]
            try:
                groups, gaps = align_chars_to_runs(text, runs)
            except Exception as e:
                print("  align fail", e); continue
            big = [(g, gi) for g, gi in gaps if g >= gap_thresh]
            print(f"\n  item{idx} chars={len(text)} runs={len(runs)} 大空隙={len(big)}")
            # 重建：按大空隙切分
            cuts = [gi + 1 for g, gi in big]
            prev = 0
            segs = []
            for c in cuts:
                segs.append(text[prev:c]); prev = c
            segs.append(text[prev:])
            for s in segs:
                if s:
                    print(f"    [{len(s):2d}] {s}")
            print("    gaps:", [(g, gi) for g, gi in sorted(gaps, key=lambda x: -x[0])[:8]])


if __name__ == "__main__":
    main()
