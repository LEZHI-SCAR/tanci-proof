# -*- coding: utf-8 -*-
"""决定性校验：把一整页的誊印 OCR 行，与 1998 正文的对应段落并排比对。

步骤：
  1. 在 1998 韵句序列里找该页的锚点（取该页里辨识度最高的 2~3 行）；
  2. 打印 1998 侧连续 24 句；
  3. 分别按 旧序 / 固定序(-cx,+cy) / 聚类序 打印誊印侧该页 24 行；
  4. 人眼判断哪种顺序与 1998 一致。

锚点选取：用「该页行中字数最多、且在全书出现次数最少的行」——保证唯一。
"""
import os
import re
import sys
import collections

import numpy as np
from PIL import Image

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import ocr_reorder as R
import lhm_align_line as A

MODELS = r"D:/Program Files/WorkBuddy/ocr_pipeline/models"
SRC = r"D:\文稿夹\新书\榴花梦-李桂玉\誊印全本"
HAN = re.compile(r"[一-鿿]")


def build_ocr():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR(det_model_path=os.path.join(MODELS, "ppocrv4/ch_PP-OCRv4_det_infer.onnx"),
                    rec_model_path=os.path.join(MODELS, "ppocrv4/ch_PP-OCRv4_rec_infer.onnx"),
                    rec_keys_path=os.path.join(MODELS, "ppocrv4/ppocr_keys_v1.txt"),
                    cls_model_path=os.path.join(MODELS, "ppocrv4/ch_ppocr_mobile_v2.0_cls_infer.onnx"))


def main():
    vol = sys.argv[1] if len(sys.argv) > 1 else "001_榴花夢_第一冊"
    pg = int(sys.argv[2]) if len(sys.argv) > 2 else 61
    ocr = build_ocr()
    d = os.path.join(SRC, vol)
    pngs = sorted(f for f in os.listdir(d) if f.endswith(".png"))
    fp = os.path.join(d, pngs[pg - 1])
    img = np.array(Image.open(fp).convert("RGB"))
    res, _ = ocr(img)
    print("框数 %d" % len(res))

    # --- 打印框的几何信息，判断聚类是否正确 ---
    print("\n框几何 (按 cx 降序):")
    for b in sorted(res, key=lambda b: -R._cx(b)):
        print("   cx=%7.1f cy=%7.1f  w=%5.1f h=%6.1f  %s"
              % (R._cx(b), R._cy(b),
                 max(abs(b[0][1][0] - b[0][0][0]), abs(b[0][2][0] - b[0][3][0])),
                 max(abs(b[0][1][1] - b[0][0][1]), abs(b[0][2][1] - b[0][3][1])),
                 b[1]))

    verses = A.load_v98_verses(verbose=False)
    texts = [v[1] for v in verses]
    cnt = collections.Counter(texts)

    old = [x[1] for x in R.reorder_old(res)]
    fix = [x[1] for x in R.reorder_fixed(res)]
    clu = [x[1] for x in R.reorder_cluster(res)]

    # --- 锚点：取最长的行，且在全书出现次数少 ---
    cands = [(len(t), cnt.get(t, 0), t) for t in clu if len(t) >= 5]
    cands.sort(key=lambda x: (x[1], -x[0]))
    anchor = None
    for L, c, t in cands:
        if c <= 3:
            # 在全书里找它
            hit = [i for i, x in enumerate(texts) if x == t]
            if hit:
                anchor = hit[0]
                print("\n锚点: 「%s」 出现 %d 次，1998 位置 %d" % (t, c, anchor))
                break
    if anchor is None:
        print("\n未找到唯一锚点")
        return
    lo = max(0, anchor - 12)
    hi = min(len(verses), anchor + 14)
    print("\n===== 1998 侧 韵句 %d~%d =====" % (lo, hi))
    for i in range(lo, hi):
        print("   V%-7d %s" % (i, verses[i][1]))

    for name, seq in (("旧序(-cx,-cy)", old), ("固定序(-cx,+cy)", fix), ("聚类序(x簇,+cy)", clu)):
        print("\n===== 誊印 %s =====" % name)
        for i, t in enumerate(seq):
            # 在 1998 里找这一行最接近的位置
            best = (-1, -1.0)
            for j in range(max(0, anchor - 20), min(len(texts), anchor + 24)):
                a = set(texts[j]) & set(t)
                s = len(a) / max(1, len(set(t)))
                if s > best[1]:
                    best = (j, s)
            print("   %2d  [V%-7d %.2f] %s" % (i, best[0], best[1], t))


if __name__ == "__main__":
    main()
