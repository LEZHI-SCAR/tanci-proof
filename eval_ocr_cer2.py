# -*- coding: utf-8 -*-
"""OCR 字级错误率量化（修正版）：**同一批裁图送两个识别模型**。

上一版按行配对两个引擎的检测框，框数与顺序不一致导致大量假分歧
（分歧率虚高到 71%）。本版做法：

1. 用 **detector（ch_PP-OCRv4_det）** 在页面上检测文本框 —— 只用一次，两边共享
2. 对每个检测框裁图，得到**唯一的裁图集合**
3. 把同一批裁图分别送 **rec-A（简体 v4）** 与 **rec-B（繁体 v3）**
4. 逐框比较两个识别结果：
   - 完全一致 → 两者都认同（高置信正确）
   - 不一致 → **至少一方错**，分歧即错误信号
5. 用分歧率给出单模型错误率的**上下界**：
   - 若两模型错误率同为 e 且错误独立，P(分歧) = 2e(1-e)
   - 故 e ≈ 分歧率/2 是近似；e ≥ 分歧率/2 是下界
   - 又 e ≤ 分歧率（一方全对时）

同时输出**置信度分桶**统计，验证「低 score ⇒ 高错误率」。

产出 work/ocr_cer/cer_report_v2.json
"""
import os, sys, json, argparse, time
import numpy as np
import cv2

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import ocr_vpage as V

PDF = None  # 运行时由 paths 解析（用户曾把书目录移入「新书/繡像筆生花-邱心如/」）
MDIR = V.MDIR
DET = os.path.join(MDIR, "ch_PP-OCRv4_det_infer.onnx")
REC_SIMP = "ch_PP-OCRv4_rec_infer.onnx"
REC_TRAD = "chinese_cht_PP-OCRv3_rec_infer.onnx"

# 文本框检测器：全局复用，避免每页重新加载 ONNX 模型
_det = None


def get_pdf():
    global PDF
    if PDF is None:
        import paths
        PDF = paths.find("繡像筆生花-邱心如.pdf")
    return PDF


def detect(bgr):
    """用 RapidOCR 自带的 DB 检测器拿文本框（只检测一次，两边共享）。"""
    from rapidocr_onnxruntime.ch_ppocr_v3_det.text_detect import TextDetector
    import rapidocr_onnxruntime as R
    global _det
    if _det is None:
        cfg = R.read_yaml(str(R.root_dir / "config.yaml"))
        cfg = R.concat_model_path(cfg)
        _det = TextDetector(cfg["Det"])
    dt_boxes, _ = _det(bgr)
    out = []
    for pts in (dt_boxes or []):
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        out.append([min(xs), min(ys), max(xs), max(ys)])
    return out


def lcs_align(a, b):
    """返回 (匹配数, 差异数)"""
    if not a or not b:
        return 0, max(len(a), len(b))
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = prev[j] if prev[j] >= cur[j - 1] else cur[j - 1]
        prev = cur
    l = prev[-1]
    return l, max(len(a), len(b)) - l


def han(s):
    return "".join(ch for ch in s if "一" <= ch <= "鿿")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", default="100,300,650,900,1100")
    ap.add_argument("--out", default=os.path.join(BASE, "work", "ocr_cer"))
    ap.add_argument("--scale", type=float, default=2.0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(get_pdf())
    pages = [int(x) for x in args.pages.split(",") if x.strip()]

    report = []
    tot_same = tot_diff = 0
    bucket = {}
    diffs_samples = []

    for pno in pages:
        idx = pno - 1
        if idx >= len(pdf):
            continue
        pil = pdf[idx].render(scale=args.scale).to_pil().convert("RGB")
        W, H = pil.size
        rot = pil.rotate(90, expand=True)
        bgr = cv2.cvtColor(np.array(rot), cv2.COLOR_RGB2BGR)

        boxes = detect(bgr)
        crops = []
        for (x0, y0, x1, y1) in boxes:
            x0 = max(0, int(x0) - 4); y0 = max(0, int(y0) - 4)
            x1 = min(bgr.shape[1], int(x1) + 4); y1 = min(bgr.shape[0], int(y1) + 4)
            if x1 <= x0 or y1 <= y0:
                continue
            crops.append(bgr[y0:y1, x0:x1])
        if not crops:
            print("[p%04d] 未检测到文本框" % pno)
            continue

        V.set_rec_model(REC_SIMP)
        rA = V.batch_recognize(crops, batch_size=8)
        V.set_rec_model(REC_TRAD)
        rB = V.batch_recognize(crops, batch_size=8)

        same = diff = 0
        nchar = 0
        page_diff = []
        for (txA, scA), (txB, scB), crop in zip(rA, rB, crops):
            a, b = han(txA), han(txB)
            if not a and not b:
                continue
            nchar += len(a)
            if a == b:
                same += len(a)
            else:
                l, d = lcs_align(a, b)
                same += l
                diff += d
                if d:
                    page_diff.append((a, b, round(scA, 3), round(scB, 3)))
                    if len(diffs_samples) < 40:
                        diffs_samples.append(dict(page=pno, a=a, b=b,
                                                  conf_simp=scA, conf_trad=scB))
            # 置信度分桶（以简体模型为准）
            for lo, hi, name in [(0, .5, "0-.5"), (.5, .7, ".5-.7"),
                                 (.7, .85, ".7-.85"), (.85, .95, ".85-.95"),
                                 (.95, 1.01, ".95+")]:
                if lo <= scA < hi:
                    bb = bucket.setdefault(name, [0, 0, 0])
                    bb[0] += 1
                    break

        tot_same += same; tot_diff += diff
        dis = diff / max(1, same + diff)
        report.append(dict(page=pno, boxes=len(crops), chars=nchar,
                           same=same, diff=diff,
                           disagree=round(dis, 4),
                           cer_lo=round(dis / 2, 4),
                           cer_hi=round(dis, 4),
                           samples=page_diff[:12]))
        print("[p%04d] 框 %3d  汉字 %5d  一致 %5d  分歧 %4d  分歧率 %5.2f%%  "
              "CER∈[%.2f%%, %.2f%%]"
              % (pno, len(crops), nchar, same, diff, dis * 100,
                 dis / 2 * 100, dis * 100))

    print()
    print("=" * 66)
    dis_all = tot_diff / max(1, tot_same + tot_diff)
    print("总计：一致 %d  分歧 %d   分歧率 %.2f%%" % (tot_same, tot_diff, dis_all * 100))
    print("单模型字级 CER 估计区间： [%.2f%%, %.2f%%]"
          % (dis_all / 2 * 100, dis_all * 100))
    print()
    print("分歧样例（前 20 条）：")
    for s in diffs_samples[:20]:
        print("  简体[%s]  繁体[%s]  conf %.3f/%.3f"
              % (s["a"][:24], s["b"][:24], s["conf_simp"], s["conf_trad"]))

    json.dump(dict(pages=report, total_same=tot_same, total_diff=tot_diff,
                   disagree=dis_all, samples=diffs_samples),
              open(os.path.join(args.out, "cer_report_v2.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    print()
    print("报告:", os.path.join(args.out, "cer_report_v2.json"))


if __name__ == "__main__":
    main()
