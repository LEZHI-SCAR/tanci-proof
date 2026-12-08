"""版面对齐分析：把一行文字切出，沿长轴做墨迹投影，与 OCR 文本逐字对齐，
检查：1) 间隙分布是否双峰 2) OCR 文本里的标点是否对应真实空隙 3) 字的网格是否规整。
"""
import os, sys, json
import numpy as np
import cv2
import pypdfium2 as pdfium

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PDF = r"D:\文稿夹\新书\繡像筆生花-邱心如.pdf"
CONF_SCALE = 2.4
WORK_SCALE = 4.0


def ink_runs(prof, thr=0):
    runs = []
    inrun = False
    for i, v in enumerate(prof):
        if v > thr and not inrun:
            s = i; inrun = True
        elif v == 0 and inrun:
            runs.append((s, i)); inrun = False
    if inrun:
        runs.append((s, len(prof)))
    return runs


def analyze(page_no, item_idx=0):
    pdf = pdfium.PdfDocument(PDF)
    pil = pdf[page_no - 1].render(scale=WORK_SCALE).to_pil().convert("L")
    rot = np.array(pil.rotate(90, expand=True))
    H, W = rot.shape
    d = json.load(open(os.path.join(BASE, "ocr_conf", f"p{page_no:04d}.json"), encoding="utf-8"))
    it = d["items"][item_idx]
    k = WORK_SCALE / CONF_SCALE
    x0 = int(it["rx0"] * k); x1 = int(it["rx1"] * k)
    y0 = int(it["ry0"] * k); y1 = int(it["ry1"] * k)
    strip = rot[y0:y1, x0:x1]
    print(f"page {page_no} item {item_idx}: strip {strip.shape}")
    print("text:", it["text"])
    print("len:", len(it["text"]))

    # 沿长轴（x，因为条带是长条）做投影
    if strip.shape[1] > strip.shape[0]:
        prof = (strip < 150).sum(axis=0)
        axis = "x"
    else:
        prof = (strip < 150).sum(axis=1)
        axis = "y"
    runs = ink_runs(prof)
    print(f"\n投影轴 {axis}, 长度 {len(prof)}, 墨迹段 {len(runs)}")
    # 段间空隙
    gaps = []
    for i in range(len(runs) - 1):
        gaps.append((runs[i + 1][0] - runs[i][1], i))
    gaps.sort(reverse=True)
    print("最大空隙 top12:", [(g[0], g[1]) for g in gaps[:12]])
    gs = sorted(g[0] for g in gaps)
    print("空隙中位", gs[len(gs) // 2] if gs else None, "分位:",
          [np.percentile(gs, p) for p in (10, 25, 50, 75, 90, 95)] if gs else [])

    # 逐字对齐：假设 n_chars 个字，均分宽度
    n = len(it["text"])
    Wlen = strip.shape[1] if axis == "x" else strip.shape[0]
    step = Wlen / n
    print(f"\n均匀步长 {step:.2f}px/字")
    # 对每个字中心，看其附近墨迹
    occ = []
    for i in range(n):
        c = int((i + 0.5) * step)
        lo = max(0, c - int(step / 2)); hi = min(len(prof), c + int(step / 2))
        occ.append(prof[lo:hi].sum())
    # 显示字符 + 墨量
    line = ""
    for ch, o in zip(it["text"], occ):
        line += f"{ch}"
    print("chars:", line)
    print("ink :", "".join("|" if o > 0 else "." for o in occ))
    # 标点位置的墨量
    for i, ch in enumerate(it["text"]):
        if not ("一" <= ch <= "鿿"):
            print(f"  非汉字 '{ch}' at {i}: 墨量={occ[i]} 邻域={occ[max(0,i-2):i+3]}")


if __name__ == "__main__":
    p = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    analyze(p, idx)
