"""把 ocr_conf 的识别框叠加到原页并编号，一次看清版面结构与框的对应关系。"""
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
    page_no = int(sys.argv[1])
    pdf = pdfium.PdfDocument(PDF)
    pil = pdf[page_no - 1].render(scale=3.0).to_pil().convert("RGB")
    W, H = pil.size
    rot = np.array(pil.rotate(90, expand=True))
    bgr = cv2.cvtColor(rot, cv2.COLOR_RGB2BGR)
    k = 3.0 / CONF_SCALE
    d = json.load(open(os.path.join(BASE, "ocr_conf", f"p{page_no:04d}.json"), encoding="utf-8"))
    for i, it in enumerate(d["items"]):
        x0 = int(it["rx0"] * k); x1 = int(it["rx1"] * k)
        y0 = int(it["ry0"] * k); y1 = int(it["ry1"] * k)
        color = (0, 200, 0) if i % 2 == 0 else (0, 120, 255)
        cv2.rectangle(bgr, (x0, y0), (x1, y1), color, 2)
        cv2.putText(bgr, str(i), (x0 + 3, max(14, y0 + 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    # 同时把每框的 OCR 文本写到框旁
    cv2.imwrite(os.path.join(OUT, f"overlay_p{page_no:04d}.png"), bgr)
    print("rot size", bgr.shape, "items", len(d["items"]))
    for i, it in enumerate(d["items"][:12]):
        print(i, it["rx0"], it["ry0"], it["rx1"], it["ry1"], "|", it["text"][:34])


if __name__ == "__main__":
    main()
