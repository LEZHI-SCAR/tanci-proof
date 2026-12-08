"""繁体模型重跑 OCR（多进程）。

关键改动：
  - rec 模型换成 chinese_cht_PP-OCRv3（繁体），与原书刻本字形匹配
  - 每页输出栏级 JSON（文本 + 框 + 分数），供后续几何对齐与断句使用
  - 多进程分片，18 核并行

输出：ocr_cht/pXXXX.json
"""
import os, sys, json, time, re
import multiprocessing as mp
import numpy as np
import cv2
import pypdfium2 as pdfium

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PDF = r"D:\文稿夹\新书\繡像筆生花-邱心如.pdf"
MDIR = os.path.join(BASE, "models")
OUT = os.path.join(BASE, "ocr_cht")
os.makedirs(OUT, exist_ok=True)
SCALE = 2.4

RE_HEAD = re.compile(r"繡像筆生花")
RE_HUI = re.compile(r"^第[0-9一二三四五六七八九十百零两]+回$")
RE_NUM = re.compile(r"^[0-9〇一二三四五六七八九十百两]{1,4}$")

_engine = None
_pdf = None


def init():
    global _engine, _pdf
    from rapidocr_onnxruntime import RapidOCR
    _engine = RapidOCR(
        det_model_path=os.path.join(MDIR, "ch_PP-OCRv4_det_infer.onnx"),
        rec_model_path=os.path.join(MDIR, "chinese_cht_PP-OCRv3_rec_infer.onnx"),
    )
    _pdf = pdfium.PdfDocument(PDF)


def filter_running(items, page_h, page_w):
    keep, dropped = [], []
    for b in items:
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


def process(page_no):
    fn = os.path.join(OUT, f"p{page_no:04d}.json")
    if os.path.exists(fn):
        return 0
    idx = page_no - 1
    try:
        page = _pdf[idx]
        pil = page.render(scale=SCALE).to_pil().convert("RGB")
        W, H = pil.size
        rot = pil.rotate(90, expand=True)
        bgr = cv2.cvtColor(np.array(rot), cv2.COLOR_RGB2BGR)
        result, _ = _engine(bgr)
        items = []
        if result:
            for box, text, score in result:
                if isinstance(score, str):
                    score = float(score)
                xs = [p[0] for p in box]; ys = [p[1] for p in box]
                rx0, ry0, rx1, ry1 = min(xs), min(ys), max(xs), max(ys)
                items.append({
                    "text": text, "score": float(score),
                    "rx0": float(rx0), "ry0": float(ry0),
                    "rx1": float(rx1), "ry1": float(ry1),
                    "oy0": float(rx0), "oy1": float(rx1),
                    "ox": float(W - (ry0 + ry1) / 2), "oy": float((rx0 + rx1) / 2),
                })
        kept, dropped = filter_running(items, H, W)
        json.dump({"page": page_no, "W": W, "H": H,
                   "items": kept, "dropped": dropped},
                  open(fn, "w", encoding="utf-8"), ensure_ascii=False)
        return 1
    except Exception as e:
        json.dump({"page": page_no, "items": [], "error": str(e)},
                  open(fn, "w", encoding="utf-8"), ensure_ascii=False)
        return -1


def main():
    a = int(sys.argv[1]); b = int(sys.argv[2])
    nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    t0 = time.time()
    with mp.Pool(nproc, initializer=init) as pool:
        for i, r in enumerate(pool.imap_unordered(process, range(a, b + 1), chunksize=4)):
            if (i + 1) % 50 == 0:
                el = time.time() - t0
                print(f"  {a+i+1}/{b}  {el:.0f}s  {(a+i+1)/el:.2f} 页/秒", flush=True)
    print("done %.1f min" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
