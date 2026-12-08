# -*- coding: utf-8 -*-
"""对比实验 v3：当前切法 vs v4 韵文感知切法（真实数据）。"""
import os, sys, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import make_final as M
import split_v4
import build_book4

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OCR_DIR = os.path.join(BASE, "ocr_cht")


def rep(c, lab, nch):
    tt = sum(c.values())
    print("%-22s 单元%6d 均长%5.2f  7字%5.1f%%  1-2字%5.1f%%  <=3字%5.1f%%  >=14字%5.1f%%"
          % (lab, tt, sum(k*v for k, v in c.items())/max(1, tt),
             c.get(7, 0)*100.0/tt,
             (c.get(1, 0)+c.get(2, 0))*100.0/tt,
             sum(v for k, v in c.items() if k <= 3)*100.0/tt,
             sum(v for k, v in c.items() if k >= 14)*100.0/tt))


def main(ncols_target=700, p0=200, p1=900):
    cA = collections.Counter(); cD = collections.Counter()
    n = 0; nch = 0
    for p in range(p0, p1):
        cf = os.path.join(OCR_DIR, "p%04d.json" % p)
        if not os.path.exists(cf):
            continue
        d = json.load(open(cf, encoding="utf-8"))
        items = d.get("items", [])
        if not items:
            continue
        rot = M.PageRenderer.get(p)
        H, W = rot.shape
        k = M.WORK_SCALE / M.CONF_SCALE
        for it in items:
            text = M.clean_text(it.get("text", ""))
            if len(text) < 8:
                continue
            x0 = max(0, int(it["rx0"]*k)); x1 = min(W, int(it["rx1"]*k))
            y0 = max(0, int(it["ry0"]*k)); y1 = min(H, int(it["ry1"]*k))
            if x1-x0 < 20 or y1-y0 < 5:
                continue
            strip = rot[y0:y1, x0:x1]
            for t, ln in build_book4.split_units_thr(strip, text):
                cA[ln] += 1
            for t in split_v4.split_column(strip, text):
                cD[len(t)] += 1
            n += 1; nch += len(text)
            if n >= ncols_target:
                break
        if n >= ncols_target:
            break
    print("栏数 %d  字符 %d" % (n, nch))
    rep(cA, "A 当前(绝对阈值+DP)", nch)
    rep(cD, "D v4(韵文感知)", nch)
    print("%-22s 均长 6.28  7字 65.2%%  1-2字  2.9%%" % "《再生缘》基准")


if __name__ == "__main__":
    main()
