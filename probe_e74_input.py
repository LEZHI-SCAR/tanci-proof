# -*- coding: utf-8 -*-
"""E-74：单字裁图的**输入形态**实验 —— 决定裁决器精度的关键。

问题：v4 在「单字裁图 → 320×48 左对齐 + 85% 空白填充」下
      argmax 命中率仅 0.2785（E-73 实测）⇒ 裁决判据精度受限。

假设：PaddleOCR rec 是**全卷积 + CTC**，宽度可变 ⇒ 单字不必塞进 320 宽画布。
      官方 resize_norm_img_chinese 会把单字放到 48×320 画布左侧（85% 空白），
      而 rec 模型的训练分布是「文本行」⇒ 单字 + 大量空白是**严重 OOD**。

三组输入形态对比（同一批有标签裁图）：
  A_pad    : 官方口径 48 高、宽至 320、右侧填 0（当前实现）
  B_tight  : 只保留有效宽度（48×W，无右侧空白）
  C_stretch: 把字横向拉满 320 宽（填满画布，形状失真）
  D_hstack : 同一字横向重复 3 次拼成 48×144（模拟"行"）

指标：
  · argmax 命中率（识别绝对准确率）
  · 成对判别力 P(s(标签) > s(随机干扰字))（裁决判据的直接上界）

用法：副环境 python probe_e74_input.py [--n 2000]
"""
import argparse
import json
import os
import random
import sys
import time
from collections import Counter

import cv2
import numpy as np
from PIL import Image

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
import adjudicate_v3 as A  # noqa: E402
from probe_e72_verdict import ctc_single_score, logsoftmax  # noqa: E402

DICT = os.path.join(BASE, "paddleocr_repo", "ppocr", "utils", "ppocr_keys_v1.txt")
IMGW, IMGH = 320, 48


def prep(img, mode):
    """img: HWC BGR uint8 → (3,48,W) float32，按指定形态。"""
    h, w = img.shape[:2]
    if mode == "A_pad":
        ratio = w * 1.0 / h
        imgW_eff = int(IMGH * max(IMGW * 1.0 / IMGH, ratio))
        rw = imgW_eff if np.ceil(IMGH * ratio) > imgW_eff else int(np.ceil(IMGH * ratio))
        rs = cv2.resize(img, (rw, IMGH)).astype("float32").transpose((2, 0, 1)) / 255.0
        rs = (rs - 0.5) / 0.5
        pad = np.zeros((3, IMGH, imgW_eff), dtype=np.float32)
        pad[:, :, 0:rw] = rs
        return pad
    if mode == "B_tight":
        ratio = w * 1.0 / h
        rw = max(1, int(np.ceil(IMGH * ratio)))
        rs = cv2.resize(img, (rw, IMGH)).astype("float32").transpose((2, 0, 1)) / 255.0
        return (rs - 0.5) / 0.5
    if mode == "C_stretch":
        rs = cv2.resize(img, (IMGW, IMGH)).astype("float32").transpose((2, 0, 1)) / 255.0
        return (rs - 0.5) / 0.5
    if mode == "D_hstack":
        ratio = w * 1.0 / h
        rw = max(1, int(np.ceil(IMGH * ratio)))
        small = cv2.resize(img, (rw, IMGH))
        tiled = np.concatenate([small, small, small], axis=1)
        rs = tiled.astype("float32").transpose((2, 0, 1)) / 255.0
        return (rs - 0.5) / 0.5
    raise ValueError(mode)


def rec_logits(pred, chars, blobs, batch_size=48):
    out = [None] * len(blobs)
    keyed = {}
    for j, b in enumerate(blobs):
        keyed.setdefault(b.shape[2], []).append((j, b))
    in_h = pred.get_input_handle(pred.get_input_names()[0])
    out_h = pred.get_output_handle(pred.get_output_names()[0])
    for W, items in keyed.items():
        for i in range(0, len(items), batch_size):
            sel = items[i:i + batch_size]
            blob = np.stack([b for _, b in sel])
            in_h.reshape(blob.shape)
            in_h.copy_from_cpu(blob)
            pred.run()
            raw = out_h.copy_to_cpu()
            arr = raw if raw.ndim == 3 else raw[None]
            for k, (j, _) in enumerate(sel):
                out[j] = np.asarray(arr[k], dtype=np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default=os.path.join(BASE, "logs", "e74_input.json"))
    a = ap.parse_args()

    ds = os.path.join(BASE, "work", "ft_dataset")
    rows = []
    for split in ("train.txt", "val.txt"):
        p = os.path.join(ds, split)
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                q = line.rstrip("\n").split("\t")
                if len(q) >= 2 and q[0]:
                    rows.append((split, q[0], q[1]))
    random.Random(1234).shuffle(rows)
    rows = rows[:a.n]
    pred, chars = A.make_predictor(os.path.join(BASE, "work", "ft_infer_v4"))
    cls_of = {c: i for i, c in enumerate(chars)}
    pool = sorted(set(open(DICT, encoding="utf-8").read().split()))
    rnd = random.Random(3)

    imgs, labs = [], []
    for split, fn, lab in rows:
        if lab not in cls_of:
            continue
        p = os.path.join(ds, fn)
        if not os.path.exists(p):
            continue
        g = np.array(Image.open(p).convert("L"))
        if g.size == 0:
            continue
        imgs.append(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
        labs.append(lab)
    print("样本 %d" % len(imgs), flush=True)

    res = {}
    for mode in ("A_pad", "B_tight", "C_stretch", "D_hstack"):
        t0 = time.time()
        blobs = [prep(im, mode) for im in imgs]
        lgs = rec_logits(pred, chars, blobs)
        hit = pair = empty = 0
        for lg, lab in zip(lgs, labs):
            lp = logsoftmax(lg)
            txt = A.ctc_decode(lp.argmax(axis=1), chars)
            hit += (txt == lab)
            empty += (not txt)
            s_t = ctc_single_score(lp, cls_of[lab])
            while True:
                d = pool[rnd.randrange(len(pool))]
                if d != lab:
                    break
            pair += (s_t > ctc_single_score(lp, cls_of[d]))
        n = len(labs)
        print("%-9s argmax %.4f｜空输出 %.4f｜成对判对 %.4f  (%.0fs)"
              % (mode, hit / n, empty / n, pair / n, time.time() - t0), flush=True)
        res[mode] = dict(argmax=hit / n, empty=empty / n, pair=pair / n, n=n)
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("-> %s" % a.out)


if __name__ == "__main__":
    main()
