"""决定性核验：把某个 OCR 栏条带还原成正向可读图，与 OCR 文本逐字对照。
用于确认：1) 栏内文字顺序是否正确 2) 逗号位置是否有真实标点 3) 留白位置对应什么。
"""
import os, sys, json
import numpy as np
import cv2
import pypdfium2 as pdfium

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PDF = r"D:\文稿夹\新书\繡像筆生花-邱心如.pdf"
OUT = os.path.join(BASE, "layout")
os.makedirs(OUT, exist_ok=True)
CONF_SCALE = 2.4
WORK_SCALE = 6.0


def main():
    page_no = int(sys.argv[1])
    item_idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    pdf = pdfium.PdfDocument(PDF)
    pil = pdf[page_no - 1].render(scale=WORK_SCALE).to_pil().convert("L")
    rot = np.array(pil.rotate(90, expand=True))
    H, W = rot.shape
    d = json.load(open(os.path.join(BASE, "ocr_conf", f"p{page_no:04d}.json"), encoding="utf-8"))
    it = d["items"][item_idx]
    k = WORK_SCALE / CONF_SCALE
    x0 = int(it["rx0"] * k); x1 = int(it["rx1"] * k)
    y0 = int(it["ry0"] * k); y1 = int(it["ry1"] * k)
    crop = rot[y0:y1, x0:x1]
    # rot = original.rotate(90 CCW)，逆旋转 90 CW 即恢复原书竖排正向
    up = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    cv2.imwrite(os.path.join(OUT, f"up_p{page_no:04d}_i{item_idx}.png"), up)
    print("OCR:", it["text"])
    print("size", up.shape)

    # 逐字切分并单独渲染前 12 字，放大到可读
    prof = (crop < 150).sum(axis=0)
    runs = []
    inrun = False
    for i, v in enumerate(prof):
        if v > 0 and not inrun:
            s = i; inrun = True
        elif v == 0 and inrun:
            runs.append((s, i)); inrun = False
    if inrun:
        runs.append((s, len(prof)))
    print("墨迹段数", len(runs), "字符数", len(it["text"]))
    txt = it["text"]
    for i, ch in enumerate(txt[:14]):
        # 假设均匀
        w = (x1 - x0) / len(txt)
        cx = int((i + 0.5) * w)
        r = int(w * 0.75)
        sub = crop[max(0, y0 - y0):, max(0, cx - r):cx + r]
        sub = rot[y0:y1, max(0, cx - r):cx + r]
        up2 = cv2.rotate(cv2.rotate(sub, cv2.ROTATE_90_CLOCKWISE), cv2.ROTATE_90_CLOCKWISE)
        up2 = cv2.resize(up2, (up2.shape[1] * 3, up2.shape[0] * 3), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(os.path.join(OUT, f"ch_p{page_no:04d}_i{item_idx}_{i}.png"), up2)
    print("写出单字图")


if __name__ == "__main__":
    main()
