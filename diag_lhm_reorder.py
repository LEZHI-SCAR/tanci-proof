# -*- coding: utf-8 -*-
"""验证新列序：三种排序的并排对照 + 与原 txt 的一一对应校验。

对每个抽样页：
  1. 重跑 det+rec，得到框与文本；
  2. 分别按 旧序(-cx,-cy) / 固定序(-cx,+cy) / 聚类序(x聚类,+cy) 排序；
  3. 校验「聚类序」与「旧序」是否**逐行一一对应**（文本完全相同）
     —— 对应得上，说明只是重排，没有增删；
  4. 打印三列并排，人眼/上下文判断哪个读得通。
"""
import os
import re
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import ocr_reorder as R

MODELS = r"D:/Program Files/WorkBuddy/ocr_pipeline/models"
SRC = r"D:\文稿夹\新书\榴花梦-李桂玉\誊印全本"
HAN = re.compile(r"[一-鿿]")


def build_ocr():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR(det_model_path=os.path.join(MODELS, "ppocrv4/ch_PP-OCRv4_det_infer.onnx"),
                    rec_model_path=os.path.join(MODELS, "ppocrv4/ch_PP-OCRv4_rec_infer.onnx"),
                    rec_keys_path=os.path.join(MODELS, "ppocrv4/ppocr_keys_v1.txt"),
                    cls_model_path=os.path.join(MODELS, "ppocrv4/ch_ppocr_mobile_v2.0_cls_infer.onnx"))


def read_orig_page(vol_dir, pg):
    """从原 txt 取第 pg 页的行。"""
    txt = os.path.join(SRC, vol_dir + ".txt")
    if not os.path.exists(txt):
        return None
    lines, cur, buf = [], None, []
    with open(txt, encoding="utf-8") as f:
        for ln in f:
            if ln.startswith("========== 第 "):
                if cur == pg:
                    lines = list(buf)
                    break
                try:
                    cur = int(ln.split()[2])
                except Exception:
                    cur = None
                buf = []
            else:
                buf.append(ln.strip())
    return [x for x in lines if x]


def main():
    ocr = build_ocr()
    vols = sys.argv[1:] or ["001_榴花夢_第一冊"]
    pgs = [int(x) for x in os.environ.get("PGS", "61,100").split(",")]
    for v in vols:
        d = os.path.join(SRC, v)
        pngs = sorted(f for f in os.listdir(d) if f.endswith(".png"))
        for pg in pgs:
            if pg > len(pngs):
                continue
            fp = os.path.join(d, pngs[pg - 1])
            img = np.array(Image.open(fp).convert("RGB"))
            t0 = time.time()
            res, _ = ocr(img)
            dt = time.time() - t0
            if not res:
                print("%s p%d 无框" % (v, pg))
                continue
            old = R.reorder_old(res)
            fix = R.reorder_fixed(res)
            clu = R.reorder_cluster(res)
            told = [x[1] for x in old]
            tclu = [x[1] for x in clu]
            same = (told == tclu)
            orig = read_orig_page(v, pg)
            match = None
            if orig is not None:
                # 原 txt 的行数与内容
                match = (len(orig), len(told),
                         sum(1 for a, b in zip(orig, told) if a == b))
            print("\n===== %s p%d  (%.1fs, %d 框) =====" % (v, pg, dt, len(res)))
            print("  旧序↔聚类序 逐行相同: %s ；原txt对照(行数,重跑行数,逐行相同数)=%s"
                  % (same, match))
            n = len(res)
            for i in range(n):
                a = R.reorder_old(res)[i][1] if i < len(res) else ""
                print("  %2d | 旧:%-22s | 聚:%-22s"
                      % (i, a[:11], tclu[i][:11]))


if __name__ == "__main__":
    main()
