"""对比测试：简体模型 vs 繁体模型（chinese_cht）在同一页上的识别差异。"""
import os, sys, json, time
import numpy as np
import cv2
import pypdfium2 as pdfium
from rapidocr_onnxruntime import RapidOCR

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PDF = r"D:\文稿夹\新书\繡像筆生花-邱心如.pdf"
MDIR = os.path.join(BASE, "models")
SCALE = 2.4


def build(rec):
    return RapidOCR(
        det_model_path=os.path.join(MDIR, "ch_PP-OCRv4_det_infer.onnx"),
        rec_model_path=os.path.join(MDIR, rec),
    )


def run(engine, pdf, idx):
    pil = pdf[idx].render(scale=SCALE).to_pil().convert("RGB")
    rot = pil.rotate(90, expand=True)
    bgr = cv2.cvtColor(np.array(rot), cv2.COLOR_RGB2BGR)
    t0 = time.time()
    result, _ = engine(bgr)
    dt = time.time() - t0
    out = []
    if result:
        for box, text, score in result:
            xs = [p[0] for p in box]; ys = [p[1] for p in box]
            out.append((min(xs), min(ys), max(xs), max(ys), text, float(score)))
    out.sort(key=lambda b: (b[1], b[0]))
    return out, dt


def main():
    pages = [int(x) for x in sys.argv[1:]] or [99]
    pdf = pdfium.PdfDocument(PDF)
    engines = {
        "simp_v4": build("ch_PP-OCRv4_rec_infer.onnx"),
        "cht_v3": build("chinese_cht_PP-OCRv3_rec_infer.onnx"),
    }
    for p in pages:
        print(f"\n===== PAGE {p} =====")
        res = {}
        for name, eng in engines.items():
            items, dt = run(eng, pdf, p - 1)
            res[name] = items
            print(f"  [{name}] {len(items)} 框  {dt:.1f}s")
        # 逐框对照（按位置匹配）
        n = min(len(res["simp_v4"]), len(res["cht_v3"]))
        diff = 0
        shown = 0
        for i in range(min(n, 40)):
            a = res["simp_v4"][i]; b = res["cht_v3"][i]
            if a[4] != b[4]:
                diff += 1
                if shown < 14:
                    print(f"   框{i}: simp={a[4][:26]!r} ({a[5]:.2f})")
                    print(f"        cht={b[4][:26]!r} ({b[5]:.2f})")
                    shown += 1
        print(f"   前{min(n,40)}框中 文本不同 {diff} 个")
        # 分数对比
        sa = np.mean([x[5] for x in res["simp_v4"]]) if res["simp_v4"] else 0
        sb = np.mean([x[5] for x in res["cht_v3"]]) if res["cht_v3"] else 0
        print(f"   平均置信度 simp={sa:.3f} cht={sb:.3f}")


if __name__ == "__main__":
    main()
