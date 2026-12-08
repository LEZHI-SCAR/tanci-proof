"""高倍细节核验：原书是否有标点/圈点；OCR 逗号位置对应什么。"""
import os, sys, json
import numpy as np
import cv2
import pypdfium2 as pdfium

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PDF = r"D:\文稿夹\新书\繡像筆生花-邱心如.pdf"
OUT = os.path.join(BASE, "layout")
os.makedirs(OUT, exist_ok=True)
CONF_SCALE = 2.4


def main():
    page_no = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    item_idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    pdf = pdfium.PdfDocument(PDF)
    for scale in (8.0,):
        pil = pdf[page_no - 1].render(scale=scale).to_pil().convert("L")
        rot = np.array(pil.rotate(90, expand=True))
        H, W = rot.shape
        d = json.load(open(os.path.join(BASE, "ocr_conf", f"p{page_no:04d}.json"), encoding="utf-8"))
        it = d["items"][item_idx]
        k = scale / CONF_SCALE
        x0 = int(it["rx0"] * k); x1 = int(it["rx1"] * k)
        y0 = int(it["ry0"] * k); y1 = int(it["ry1"] * k)
        print(f"scale {scale}: rot {W}x{H}, strip x{x0}-{x1} y{y0}-{y1}")
        n = len(it["text"])
        print("text:", it["text"])
        # 逗号位置
        for i, ch in enumerate(it["text"]):
            if not ("\u4e00" <= ch <= "\u9fff"):
                cx = x0 + int((i + 0.5) * (x1 - x0) / n)
                cy = (y0 + y1) // 2
                r = 260
                crop = rot[max(0, cy - r):cy + r, max(0, cx - r):cx + r]
                fn = os.path.join(OUT, f"p{page_no:04d}_i{item_idx}_punct{i}_u{ord(ch):04x}.png")
                cv2.imwrite(fn, crop)
                print("  wrote", fn, crop.shape)
        # 整条 strip（缩一半）
        strip = rot[y0:y1, x0:x1]
        cv2.imwrite(os.path.join(OUT, f"p{page_no:04d}_i{item_idx}_strip.png"),
                    cv2.resize(strip, (strip.shape[1] // 2, strip.shape[0] // 2)))


if __name__ == "__main__":
    main()
