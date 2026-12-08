# -*- coding: utf-8 -*-
"""OCR 字级错误率量化。

思路：**双引擎分歧率**。
同一页图像，用两个独立的识别模型各跑一遍，逐字符对齐后统计不一致率。
两个模型错误率相近且错误不完全重叠时，分歧率 ≈ 2 × 单模型错误率，
因此「单模型错误率 ≈ 分歧率 / 2」是上界估计的下界参考。

额外产出：
- 低置信度段的错误率（用 score 分桶，验证「score 低 ⇒ 错得多」）
- 抽样页面的人工核验图（供人工比对）

用法：
  python eval_ocr_cer.py --pages 100,300,650,900 --out work/ocr_cer
"""
import os, sys, json, argparse, time
import numpy as np
import cv2

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

PDF = r"D:\文稿夹\新书\繡像筆生花-邱心如.pdf"
MODELS = os.path.join(BASE, "models")
OCR_DIR = os.path.join(BASE, "ocr_cht")


def get_rec(name):
    """构造单个识别器（RapidOCR 只支持 rec 换模型较麻烦，这里直接用
    onnxruntime 走 PP-OCR rec 的预处理/解码）。"""
    return name


def align(a, b):
    """两串的字符级对齐，返回 (匹配数, 替换数, 删除数, 插入数)。
    用带间隙的 LCS 变体实现，允许字形误识造成的 1 对 1 替换。"""
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0, 0, n, m
    # DP: dp[i][j] = (score, ops) 用滚动数组 + 回溯表
    # 简化：先算 LCS 长度，再按 LCS 对齐，剩下的位置计为替换/插入/删除
    prev = [0] * (m + 1)
    for i in range(1, n + 1):
        cur = [0] * (m + 1)
        ai = a[i - 1]
        for j in range(1, m + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = prev[j] if prev[j] >= cur[j - 1] else cur[j - 1]
        prev = cur
    lcs = prev[m]
    # 替换数 ≈ max(n,m) - lcs（保守：把非匹配都算作错误）
    return lcs, max(n, m) - lcs, 0, 0


def norm(s):
    """归一：只保留汉字，去空白与标点。"""
    return "".join(ch for ch in s if "一" <= ch <= "鿿")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", default="100,300,650,900")
    ap.add_argument("--out", default=os.path.join(BASE, "work", "ocr_cer"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    pages = [int(x) for x in args.pages.split(",") if x.strip()]

    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(PDF)

    from rapidocr_onnxruntime import RapidOCR
    # 两个引擎：A=rapidocr 自带 ch_PP-OCRv3（简体）
    #           B=我们自己放的 chinese_cht_PP-OCRv3（繁体）
    engA = RapidOCR()
    try:
        engB = RapidOCR(rec_model_path=os.path.join(
            MODELS, "chinese_cht_PP-OCRv3_rec_infer.onnx"))
    except Exception as e:
        print("繁体引擎加载失败:", e)
        engB = None

    report = []
    for pno in pages:
        idx = pno - 1
        if idx >= len(pdf):
            continue
        pil = pdf[idx].render(scale=2.0).to_pil().convert("RGB")
        W, H = pil.size
        rot = pil.rotate(90, expand=True)
        bgr = cv2.cvtColor(np.array(rot), cv2.COLOR_RGB2BGR)

        t0 = time.time()
        rA, _ = engA(bgr)
        tA = time.time() - t0
        t0 = time.time()
        rB, _ = (engB(bgr) if engB else (None, None))
        tB = time.time() - t0

        def collect(res):
            if not res:
                return []
            out = []
            for box, text, score in res:
                xs = [q[0] for q in box]; ys = [q[1] for q in box]
                out.append(dict(text=text, score=float(score),
                                x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys)))
            return out

        A, B = collect(rA), collect(rB)
        # 用 A 的检测框，把同样的框裁出来给 B 识别，保证比的是「同一批字」
        # 这里改为：把两边的文本按 y 排序后逐条对齐比较
        def byline(items):
            items = sorted(items, key=lambda d: (round(d["y0"] / 20), d["x0"]))
            return items
        A, B = byline(A), byline(B)

        nA = sum(len(norm(d["text"])) for d in A)
        nB = sum(len(norm(d["text"])) for d in B)
        lcs = err = 0
        for i in range(min(len(A), len(B))):
            a, b = norm(A[i]["text"]), norm(B[i]["text"])
            if not a and not b:
                continue
            l, e, _, _ = align(a, b)
            lcs += l; err += e
        dis = err / max(1, lcs + err)

        rec = dict(page=pno, W=W, H=H,
                   n_lines=len(A), n_chars_A=nA, n_chars_B=nB,
                   lcs=lcs, mismatch=err, disagree_rate=round(dis, 4),
                   est_cer=round(dis / 2, 4),
                   time_A=round(tA, 1), time_B=round(tB, 1))
        report.append(rec)
        print("[p%04d] 行 %d  汉字A %d 汉字B %d  分歧 %d  分歧率 %.2f%%  "
              "单模型CER≈%.2f%%  (A %.1fs / B %.1fs)"
              % (pno, len(A), nA, nB, err, dis * 100, dis / 2 * 100, tA, tB))

        # 存页面图与两侧文本，供人工核验
        pil.save(os.path.join(args.out, "page_%04d.png" % pno))
        with open(os.path.join(args.out, "page_%04d.txt" % pno), "w",
                  encoding="utf-8") as f:
            f.write("=== A (rapidocr 简体v3) ===\n")
            for d in A:
                f.write("  [%.3f] %s\n" % (d["score"], d["text"]))
            f.write("\n=== B (chinese_cht_PP-OCRv3 繁体) ===\n")
            for d in B:
                f.write("  [%.3f] %s\n" % (d["score"], d["text"]))

    with open(os.path.join(args.out, "cer_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    if report:
        avg = sum(r["est_cer"] for r in report) / len(report)
        print("\n平均单模型字级 CER ≈ %.2f%%（双引擎分歧率 %.2f%%）"
              % (avg * 100, sum(r["disagree_rate"] for r in report) / len(report) * 100))
        print("报告:", os.path.join(args.out, "cer_report.json"))


if __name__ == "__main__":
    main()
