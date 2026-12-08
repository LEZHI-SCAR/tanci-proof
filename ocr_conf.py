"""重跑 OCR 并输出带置信度的逐字数据。

每页输出 JSON：{page, items:[{text, score, ox, oy, rx0, ry0, rx1, ry1}]}
同时输出纯文本与「逐字置信度」清单，供机械校对定位可疑字。
"""
import os, json, sys, time
import numpy as np
import cv2
import pypdfium2 as pdfium
from rapidocr_onnxruntime import RapidOCR

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PDF = r"D:\文稿夹\新书\繡像筆生花-邱心如.pdf"
MDIR = os.path.join(BASE, "models")
OUT = os.path.join(BASE, "ocr_conf")
os.makedirs(OUT, exist_ok=True)

engine = RapidOCR(
    det_model_path=os.path.join(MDIR, "ch_PP-OCRv4_det_infer.onnx"),
    rec_model_path=os.path.join(MDIR, "ch_PP-OCRv4_rec_infer.onnx"),
)
pdf = pdfium.PdfDocument(PDF)
N = len(pdf)
SCALE = 2.4

RE_HEAD = re.compile(r"繡像筆生花") if False else None
import re
RE_HEAD = re.compile(r"繡像筆生花")
RE_HUI = re.compile(r"^第[0-9一二三四五六七八九十百零两]+回$")
RE_NUM = re.compile(r"^[0-9〇一二三四五六七八九十百两]{1,4}$")


def filter_running(boxes, page_h, page_w):
    if not boxes:
        return boxes, []
    keep, dropped = [], []
    for b in boxes:
        t = b["text"].strip()
        box_w = b["ry1"] - b["ry0"]
        if len(t) <= 16 and box_w < page_w * 0.6 and b["oy1"] < page_h * 0.075:
            dropped.append(("head-geo", t)); continue
        if len(t) <= 4 and box_w < page_w * 0.15 and b["ox"] < page_w * 0.08:
            dropped.append(("num-geo", t)); continue
        if RE_HEAD.search(t) and len(t) <= 16:
            dropped.append(("head", t)); continue
        if RE_HUI.match(t) and box_w < page_w * 0.25 and len(t) <= 6:
            dropped.append(("hui", t)); continue
        if RE_NUM.match(t) and box_w < page_w * 0.15:
            dropped.append(("num", t)); continue
        keep.append(b)
    return keep, dropped


def run(start, end):
    for i in range(start, min(end, N)):
        fn = os.path.join(OUT, f"p{i+1:04d}.json")
        if os.path.exists(fn):
            continue
        try:
            page = pdf[i]
            pil = page.render(scale=SCALE).to_pil().convert("RGB")
            W, H = pil.size
            rot = pil.rotate(90, expand=True)
            bgr = cv2.cvtColor(np.array(rot), cv2.COLOR_RGB2BGR)
            result, _ = engine(bgr)
            items = []
            if result:
                for box, text, score in result:
                    xs = [p[0] for p in box]; ys = [p[1] for p in box]
                    rx0, ry0, rx1, ry1 = min(xs), min(ys), max(xs), max(ys)
                    ox = W - (ry0 + ry1) / 2
                    oy = (rx0 + rx1) / 2
                    items.append({
                        "text": text, "score": float(score),
                        "ox": float(ox), "oy": float(oy),
                        "rx0": float(rx0), "ry0": float(ry0),
                        "rx1": float(rx1), "ry1": float(ry1),
                        "oy0": float(rx0), "oy1": float(rx1),
                        "bw": float(ry1 - ry0), "bh": float(rx1 - rx0),
                    })
            kept, dropped = filter_running(items, H, W)
            json.dump({"page": i + 1, "W": W, "H": H,
                       "items": kept, "dropped": dropped},
                      open(fn, "w", encoding="utf-8"), ensure_ascii=False)
            if (i - start) % 50 == 0:
                print(f"  ...{i+1}/{N}", flush=True)
        except Exception as e:
            print("ERR", i + 1, e, flush=True)
            json.dump({"page": i + 1, "items": [], "error": str(e)},
                      open(fn, "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    a = int(sys.argv[1]); b = int(sys.argv[2])
    t0 = time.time()
    run(a, b)
    print("done %.1f min" % ((time.time() - t0) / 60))
