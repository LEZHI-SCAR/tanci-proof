"""渲染原书页面裁片，目视核验版面结构（字数/栏数/有无句读）。"""
import os, sys
import numpy as np
import pypdfium2 as pdfium
import cv2

PDF = r"D:\文稿夹\新书\繡像筆生花-邱心如.pdf"
OUT = r"D:\Program Files\WorkBuddy\bshtmp\layout"
os.makedirs(OUT, exist_ok=True)


def render(page_no, scale=4.0, rotate=0):
    pdf = pdfium.PdfDocument(PDF)
    pil = pdf[page_no - 1].render(scale=scale).to_pil().convert("L")
    if rotate:
        pil = pil.rotate(rotate, expand=True)
    return np.array(pil)


def main():
    pages = [int(x) for x in sys.argv[1:]] or [100]
    for p in pages:
        img = render(p, scale=4.0)
        H, W = img.shape
        print(f"page {p}: {W}x{H}")
        # 原图（未旋转）整页缩略
        small = cv2.resize(img, (W // 3, H // 3), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(OUT, f"p{p:04d}_full.png"), small)
        # 上半部细节
        top = img[: H // 2, :]
        top_s = cv2.resize(top, (W // 2, H // 4), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(OUT, f"p{p:04d}_top.png"), top_s)
        # 右上角 1/6 高倍细节，用于看有无句读
        det = img[100:500, W - 900: W - 300]
        cv2.imwrite(os.path.join(OUT, f"p{p:04d}_detail.png"), det)
        print("  wrote", OUT)


if __name__ == "__main__":
    main()
