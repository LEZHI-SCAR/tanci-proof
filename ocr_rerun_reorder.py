# -*- coding: utf-8 -*-
"""《榴花梦》誊印本 **重跑 OCR 并按正确列序重排**。

为什么要重跑
------------
现存 OCR txt 的行序是 `(-cx, -cy)`（栏内自下而上），与正确阅读顺序
（竖栏右→左、栏内上→下）相反，导致行级对齐器无法工作。
页 61 实测（diag_lhm_order_cmp.py）：
  * 旧序  -> 1998 韵句序号 V13,V12,V11,V16,V15,V14,V18,V22,V21,...（局部倒置）
  * 新序  -> V11,V12,V13,V14,V15,V16,V18,V21,V22,V24,...（严格单调，缺 4 句
             正是检测漏掉的竖行）
所以必须拿到框坐标才能复原列序 —— 而框坐标只能重跑检测才有。

本脚本
------
  * 重跑 det+rec（与原 OCR 完全同参，识别结果逐字不变，只改行序）；
  * 用 `ocr_reorder.reorder_cluster`（x 聚类 + 栏内 cy 升序）排序列序；
  * 输出到新目录 `誊印全本_正序/`，**绝不覆盖原始 txt**；
  * 可断点续跑（已写过的页自动跳过）；
  * 多进程并行，每进程限 ONNX 线程数。

用法:
  python ocr_rerun_reorder.py --workers 8 --threads 2
  python ocr_rerun_reorder.py --verify-only          # 只核对卷/页映射
"""
import os
import re
import sys
import json
import time
import argparse
import multiprocessing as mp

SRC = r"D:\文稿夹\新书\榴花梦-李桂玉\誊印全本"
DST = r"D:\文稿夹\新书\榴花梦-李桂玉\誊印全本_正序"
MODELS = r"D:/Program Files/WorkBuddy/ocr_pipeline/models"
HERE = r"D:\Program Files\WorkBuddy\bshtmp"


def vol_key(name):
    """取中文册名（末段），用于 PDF/PNG目录/OCRtxt 三者配对。"""
    base = os.path.splitext(name)[0]
    return base.split("_")[-1]


def discover():
    """-> [(pdf_stem, png_dir, ocr_txt_name)]，按册名配对。"""
    pdfs = sorted(f[:-4] for f in os.listdir(SRC) if f.endswith(".pdf"))
    txts = sorted(f for f in os.listdir(SRC) if f.endswith(".txt"))
    by_key = {}
    for t in txts:
        by_key.setdefault(vol_key(t), []).append(t)
    out = []
    for p in pdfs:
        k = vol_key(p)
        cand = by_key.get(k, [])
        if len(cand) != 1:
            # 册名重复时退化为「后缀包含」匹配
            cand = [t for t in txts if vol_key(t) == k]
        if len(cand) != 1:
            print("  !! 册名 %s 匹配到 %d 个 txt，跳过" % (k, len(cand)))
            continue
        out.append((p, p, cand[0]))
    return out


def count_pages(txt_path):
    """原 txt 的页数（按 '========== 第 N 页' 计）。"""
    n = 0
    with open(txt_path, encoding="utf-8") as f:
        for ln in f:
            if ln.startswith("========== 第 "):
                n += 1
    return n


def done_pages(txt_path):
    s = set()
    if not os.path.exists(txt_path):
        return s
    cur, buf = None, []
    def flush():
        if cur is not None and any(x and not x.startswith("[") for x in buf):
            s.add(cur)
    with open(txt_path, encoding="utf-8") as f:
        for ln in f:
            if ln.startswith("========== 第 "):
                flush()
                try:
                    cur = int(ln.split()[2])
                except Exception:
                    cur = None
                buf = []
            else:
                buf.append(ln.strip())
    flush()
    return s


def worker(args):
    (items, wid, threads, dst) = args
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.join(r"D:\Program Files\WorkBuddy\ocr_pipeline",
                                    "scripts"))
    import ocr_threadlimit
    ocr_threadlimit.limit(threads)
    import numpy as np
    from PIL import Image
    import cv2
    from rapidocr_onnxruntime import RapidOCR
    import ocr_reorder as R

    ocr = RapidOCR(det_model_path=os.path.join(MODELS, "ppocrv4/ch_PP-OCRv4_det_infer.onnx"),
                    rec_model_path=os.path.join(MODELS, "ppocrv4/ch_PP-OCRv4_rec_infer.onnx"),
                    rec_keys_path=os.path.join(MODELS, "ppocrv4/ppocr_keys_v1.txt"),
                    cls_model_path=os.path.join(MODELS, "ppocrv4/ch_ppocr_mobile_v2.0_cls_infer.onnx"))

    t0 = time.time()
    npage = 0
    for (pdf_stem, png_dir, ocr_txt) in items:
        src_txt = os.path.join(SRC, ocr_txt)
        out_txt = os.path.join(dst, ocr_txt)
        if os.path.exists(out_txt):
            d = done_pages(out_txt)
            if len(d) >= count_pages(src_txt):
                continue
        else:
            d = set()
        pdir = os.path.join(SRC, png_dir)
        pngs = sorted(f for f in os.listdir(pdir) if f.endswith(".png"))
        with open(out_txt, "a", encoding="utf-8") as fo:
            for i, png in enumerate(pngs):
                pg = i + 1
                if pg in d:
                    continue
                fp = os.path.join(pdir, png)
                try:
                    img = cv2.cvtColor(np.array(Image.open(fp).convert("RGB")),
                                       cv2.COLOR_RGB2BGR)
                    res, _ = ocr(img)
                    if res:
                        lines = [x[1] for x in R.reorder_cluster(res)]
                    else:
                        lines = ["无识别文字"]
                except Exception as ex:
                    lines = ["[失败 %s]" % ex]
                fo.write("========== 第 %04d 页 ==========\n" % pg)
                fo.write("\n".join(lines) + "\n\n")
                fo.flush()
                npage += 1
        print("[w%d] %s 完成，用时 %.0fs" % (wid, ocr_txt, time.time() - t0), flush=True)
    return npage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--limit-volumes", type=int, default=0)
    a = ap.parse_args()

    items = discover()
    print("配对到 %d 册" % len(items))
    if a.limit_volumes:
        items = items[:a.limit_volumes]

    if a.verify_only:
        bad = 0
        for (pdf_stem, png_dir, ocr_txt) in items:
            pdir = os.path.join(SRC, png_dir)
            npng = len([f for f in os.listdir(pdir) if f.endswith(".png")])
            ntxt = count_pages(os.path.join(SRC, ocr_txt))
            ok = (npng == ntxt)
            if not ok:
                bad += 1
            if not ok or len(items) < 8:
                print("  %-28s PNG %4d 页 / txt %4d 页  %s"
                      % (pdf_stem, npng, ntxt, "OK" if ok else "!! 不一致"))
        print("页数不一致的册：%d / %d" % (bad, len(items)))
        return

    os.makedirs(DST, exist_ok=True)
    # 按册轮流分给各 worker（页数多的先分，保证负载均衡）
    items = sorted(items, key=lambda x: -len(os.listdir(os.path.join(SRC, x[1]))))
    shards = [[] for _ in range(a.workers)]
    for i, it in enumerate(items):
        shards[i % a.workers].append(it)

    t0 = time.time()
    ctx = mp.get_context("spawn")
    procs = []
    for w, sh in enumerate(shards):
        if not sh:
            continue
        p = ctx.Process(target=worker, args=((sh, w, a.threads, DST),))
        p.start()
        procs.append(p)
    total = 0
    for p in procs:
        p.join()
        total += p.exitcode or 0
    print("全部结束，退出码 %s，用时 %.0fs" % (total, time.time() - t0))


if __name__ == "__main__":
    main()
