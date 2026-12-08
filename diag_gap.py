# -*- coding: utf-8 -*-
"""诊断：几何断句阈值 GEO_THRESH 是否过细。

对抽样页的每个 OCR 框（一个竖栏）计算：
  * 墨迹间隙列表
  * 归一化间隙 gap / pitch（pitch = 栏长 / 字数）
  * 在不同阈值下切出的单元长度分布

目的：找出「字内间隙」与「句间间隙」的真实分界，
以及当前 GEO_THRESH=20 落在分界的哪一侧。
"""
import os, sys, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import numpy as np
import cv2
import make_final as M

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OCR_DIR = os.path.join(BASE, "ocr_cht")
SCALE = 0.5          # 只做统计，可用低倍率

# 归一化间隙直方图
hist = collections.Counter()
gaps_raw = []
samples = []          # (page, box_text, gaps_norm)

def main(npages=40, start=200):
    base = json.load(open(os.path.join(BASE, "work", "book_base.json"), encoding="utf-8"))
    base_by_p = {pg["p"]: pg for pg in base["pages"]}

    eng = None
    from rapidocr_onnxruntime import RapidOCR
    eng = RapidOCR(det_model_path=os.path.join(BASE,"models","ch_PP-OCRv4_det_infer.onnx"),
                   rec_model_path=os.path.join(BASE,"models","ch_PP-OCRv4_rec_infer.onnx"))

    nbox = 0
    for p in range(start, start+npages*3):
        cf = os.path.join(OCR_DIR, "p%04d.json" % p)
        if not os.path.exists(cf):
            continue
        pg = base_by_p.get(p)
        if pg is None or pg["kind"] in ("title","toc","portrait"):
            continue
        if len(samples) >= npages:
            break
        d = json.load(open(cf, encoding="utf-8"))
        rot = M.PageRenderer.get(p)
        H, W = rot.shape
        k = M.WORK_SCALE / M.CONF_SCALE
        for it in d.get("items", []):
            text = M.clean_text(it.get("text",""))
            if len(text) < 10:
                continue
            x0 = max(0,int(it["rx0"]*k)); x1 = min(W,int(it["rx1"]*k))
            y0 = max(0,int(it["ry0"]*k)); y1 = min(H,int(it["ry1"]*k))
            if x1-x0 < 20 or y1-y0 < 5:
                continue
            strip = rot[y0:y1, x0:x1]
            if strip.shape[1] >= strip.shape[0]:
                prof = (strip < 150).sum(axis=0)
            else:
                prof = (strip < 150).sum(axis=1)
            runs = M.ink_runs(prof)
            if len(runs) < 2:
                continue
            gs = [runs[i+1][0]-runs[i][1] for i in range(len(runs)-1)]
            n = len([c for c in text if not c.isspace()])
            L = runs[-1][1]-runs[0][0]
            pitch = L/max(n,1)
            gn = [g/pitch for g in gs if g>0]
            if not gn:
                continue
            nbox += 1
            for v in gn:
                hist[round(v*4)/4.0] += 1
            gaps_raw.extend(gn)
            if len(samples) < npages:
                samples.append((p, text, gn))
            break   # 每页取 1 栏，控制开销

    print("样本栏数 %d  归一化间隙总数 %d" % (nbox, len(gaps_raw)))
    print("--- 归一化间隙直方图 (gap/pitch) ---")
    tot = sum(hist.values())
    for k_ in sorted(hist):
        v = hist[k_]
        if v*100.0/tot < 0.15 and k_ > 2.0:
            continue
        print("  %5.2f  %6d  %5.2f%%  %s" % (k_, v, v*100.0/tot, "#"*int(v*60.0/tot)))
    arr = np.array(gaps_raw)
    for q in [10,25,50,60,70,75,80,85,90,95,99]:
        print("  P%02d = %.2f" % (q, np.percentile(arr,q)))

    # 不同阈值下的单元长度分布
    print("\n--- 阈值 -> 单元长度分布 ---")
    for thr in [15,20,25,30,35,40,50,60,70]:
        c = collections.Counter()
        for p, text, gn in samples:
            n = len([ch for ch in text if not ch.isspace()])
            cuts = sum(1 for g in gn if g*1.0 >= thr)
            # 按比例分配
            parts = cuts+1
            base_len = n//parts; rem = n % parts
            for i in range(parts):
                c[base_len + (1 if i < rem else 0)] += 1
        tt = sum(c.values())
        short = sum(v for k_,v in c.items() if k_<=3)
        print("  thr=%3d  单元均长 %5.2f  <=3字占 %5.1f%%  7字占 %5.1f%%  11+字占 %5.1f%%"
              % (thr, sum(k_*v for k_,v in c.items())/tt,
                 short*100.0/tt, c.get(7,0)*100.0/tt,
                 sum(v for k_,v in c.items() if k_>=11)*100.0/tt))

if __name__ == "__main__":
    main()
