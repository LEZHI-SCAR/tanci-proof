# -*- coding: utf-8 -*-
"""E-77：★ **完全独立于 OCR 模型**的裁决交叉验证 —— 字形模板匹配。

动机：E-70~E-74 全部依赖 OCR 模型的输出 ⇒ 缺一个**独立判据**（项目纪律：
      自动指标的收益必须用独立判据复核）。E-76 的「交换检验」按定义
      必然恒翻转（m2 ≡ −m1）⇒ 是空检验，已弃。

本探针的判据：**渲染字形 vs 刻本裁图的形状匹配**。
  · 把候选字 dc / nc 用系统 CJK 字体（楷/宋/黑/仿）渲染成二值图；
  · 与刻本裁图做归一化互相关 / IoU 类匹配（对笔画粗细、位置抖动鲁棒）；
  · 取匹配分更高者。
  ⇒ **完全不经过任何 OCR 模型**，与 E-72~E-74 的结论形成真正的交叉验证。

价值：
  1) 若模板匹配与模型判据的**一致率很高** ⇒ 两条独立证据链互证 ⇒ 判据可信；
  2) 若一致率低 ⇒ 至少一方不可靠，需人工判读定位。

用法：副环境 python probe_e77_template.py [--n 1500] [--fonts simkai,simsun,simhei]
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import Counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

FONT_DIR = r"C:\Windows\Fonts"
FONT_FILES = {
    "simkai": "simkai.ttf",
    "simsun": "simsun.ttc",
    "simhei": "simhei.ttf",
    "simfang": "simfang.ttf",
    "STKAITI": "STKAITI.TTF",
}
SZ = 64


def render(ch, font_path):
    """渲染单字为二值图（黑字白底），返回 float32 0~1。"""
    try:
        font = ImageFont.truetype(font_path, SZ)
    except Exception:
        return None
    img = Image.new("L", (SZ * 2, SZ * 2), 255)
    d = ImageDraw.Draw(img)
    try:
        d.text((SZ // 2, SZ // 4), ch, font=font, fill=0)
    except Exception:
        return None
    a = np.array(img)
    if a.min() > 200:            # 字形缺失（豆腐块）
        return None
    return (a < 200).astype(np.float32)


def shape_match(crop, tmpl):
    """刻本裁图 vs 模板：IoU + 中心对齐的形状相似度。"""
    if tmpl is None:
        return -1.0
    c = (crop < 160).astype(np.float32)
    t = tmpl
    # 双方裁到 bbox 后统一缩放到 48x48
    def norm(x):
        ys, xs = np.nonzero(x)
        if len(ys) == 0:
            return None
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        if y1 - y0 < 4 or x1 - x0 < 4:
            return None
        r = x[y0:y1, x0:x1]
        r = cv2.resize(r, (48, 48), interpolation=cv2.INTER_AREA)
        return (r > 0.35).astype(np.float32)
    a, b = norm(c), norm(t)
    if a is None or b is None:
        return -1.0
    inter = float((a * b).sum())
    union = float(((a + b) > 0).sum())
    iou = inter / max(1.0, union)
    # 补：形状 Dice
    dice = 2 * inter / max(1.0, float(a.sum() + b.sum()))
    return 0.5 * iou + 0.5 * dice


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--fonts", default="simkai,simsun,simhei,simfang")
    ap.add_argument("--out", default=os.path.join(BASE, "logs", "e77_template.json"))
    a = ap.parse_args()

    import build_ft_dataset as BFD
    import adjudicate_v3 as A
    import adjudicate_v4 as V
    import ocr_tyh_jie_mp as M
    import difflib
    import opencc
    from probe_e72_verdict import ctc_single_score, logsoftmax

    # ---- 对齐（与 v4 同口径）----
    rec, refs, cells_map, npages = BFD.rebuild_stream_ft()
    np_flat = open(BFD.NP_TEXT, encoding="utf-8").read()
    np_han = "".join(BFD.HAN.findall(np_flat))
    cc = opencc.OpenCC("s2t")
    np_t = cc.convert(np_han)
    u_kb = BFD.uniq4_index(rec)
    u_np = BFD.uniq4_index(np_t)
    both = set(u_kb) & set(u_np)
    chain = BFD.lis_chain([(u_kb[g], u_np[g]) for g in both])
    N, ERRRUN_MAX, GAP_MAX = BFD.N, BFD.ERRRUN_MAX, BFD.GAP_MAX
    subs = []
    for k in range(len(chain) - 1):
        (a1, b1), (a2, b2) = chain[k], chain[k + 1]
        sd = rec[a1 + N:a2]
        ss = np_t[b1 + N:b2]
        if not sd and not ss:
            continue
        if max(len(sd), len(ss)) > GAP_MAX:
            continue
        sm = difflib.SequenceMatcher(None, sd, ss, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag != "replace":
                continue
            bd, bs = sd[i1:i2], ss[j1:j2]
            L = BFD.longest_unequal_run(bd, bs) if len(bd) == len(bs) else 999
            if L > ERRRUN_MAX or (len(bd) != len(bs) and min(len(bd), len(bs)) > 6):
                continue
            for t in range(min(len(bd), len(bs))):
                subs.append((a1 + N + i1 + t, bd[t], bs[t]))
    target = [(rp, dc, nc) for rp, dc, nc in subs if cc.convert(dc) != nc]
    print("真异文候选 %d" % len(target), flush=True)
    if a.n:
        target = target[:a.n]

    dict_chars = set(open(V.DICT_PATH, encoding="utf-8").read().split())
    pc_g, pc_f, pc_j = {}, {}, {}

    def page_img(page):
        if page not in pc_g:
            png = os.path.join(BASE, "books", "yuchuanyuan_ft", "img", "s100",
                               "p%05d.png" % page)
            pc_g[page] = (np.array(Image.open(png).convert("L"))
                          if os.path.exists(png) else None)
            if pc_g[page] is not None:
                M.calibrate_ink(pc_g[page])
                pc_f[page] = M.find_frame(pc_g[page])
        return pc_g.get(page)

    def page_json(page):
        if page not in pc_j:
            pc_j[page] = json.load(open(os.path.join(
                BASE, "books", "yuchuanyuan_ft", "ocr", "p%04d.json" % page),
                encoding="utf-8"))
        return pc_j[page]

    def crop_at(rp):
        page, col, gi = refs[rp]
        page = int(page)
        g = page_img(page)
        if g is None:
            return None
        cols = sorted(page_json(page).get("items", []), key=lambda x: -x["ox"])
        if col >= len(cols):
            return None
        cells = cols[col].get("_cells", [])
        if gi >= len(cells):
            return None
        aa, bb = cells[gi]
        if bb - aa < 12:
            return None
        it = cols[col]
        x0 = int(it["ox"] - it["rx1"] / 2)
        x1 = int(it["ox"] + it["rx1"] / 2)
        top, bottom, _, _ = pc_f[page]
        crop = g[top + 29 + aa:top + 29 + bb, max(0, x0):x1]
        if crop.size == 0 or (crop < 150).mean() < 0.03:
            return None
        return crop

    crops, metas = [], []
    for rp, dc, nc in target:
        if nc not in dict_chars or len(nc) != 1 or len(dc) != 1:
            continue
        c = crop_at(rp)
        if c is None:
            continue
        crops.append(c if c.ndim == 2 else cv2.cvtColor(c, cv2.COLOR_BGR2GRAY))
        metas.append((rp, dc, nc))
    print("可裁 %d" % len(crops), flush=True)

    # ---- 模型判据（E-72 口径）----
    pred, chars = A.make_predictor(os.path.join(BASE, "work", "ft_infer_v4"))
    cls_of = {c: i for i, c in enumerate(chars)}
    t0 = time.time()
    lgs = V.rec_logits(pred, chars,
                      [c if c.ndim == 3 else cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)
                       for c in crops])
    print("模型推理完成 %.0fs" % (time.time() - t0), flush=True)

    # ---- 模板匹配 ----
    fnames = [x for x in a.fonts.split(",") if x in FONT_FILES]
    tmpl_cache = {}

    def get_tmpl(ch):
        if ch in tmpl_cache:
            return tmpl_cache[ch]
        vals = []
        for fn in fnames:
            t = render(ch, os.path.join(FONT_DIR, FONT_FILES[fn]))
            if t is not None:
                vals.append(t)
        tmpl_cache[ch] = vals
        return vals

    st = Counter()
    rows = []
    for (rp, dc, nc), crop, lg in zip(metas, crops, lgs):
        if lg is None:
            continue
        lp = logsoftmax(lg)
        s_dc = ctc_single_score(lp, cls_of.get(dc, 0))
        s_nc = ctc_single_score(lp, cls_of.get(nc, 0))
        m_model = s_nc - s_dc

        td = get_tmpl(dc)
        tn = get_tmpl(nc)
        if not td or not tn:
            st["no_tmpl"] += 1
            continue
        m_td = max(shape_match(crop, t) for t in td)
        m_tn = max(shape_match(crop, t) for t in tn)
        m_tmpl = m_tn - m_td      # >0 ⇒ 字形更像 nc
        st["n"] += 1
        same = ((m_model > 0) == (m_tmpl > 0))
        st["agree"] += same
        if abs(m_model) >= 1.0:
            st["n_conf"] += 1
            st["agree_conf"] += same
        if abs(m_tmpl) >= 0.03:
            st["n_tconf"] += 1
            st["agree_tconf"] += same
        if abs(m_model) >= 1.0 and abs(m_tmpl) >= 0.03:
            st["n_both"] += 1
            st["agree_both"] += same
        rows.append([rp, dc, nc, round(m_model, 4), round(m_tmpl, 4),
                     int(same)])

    n = max(1, st["n"])
    print("\n=== E-77 模板匹配 × 模型判据 交叉验证（n=%d）===" % st["n"])
    print("  全体一致率          %.4f" % (st["agree"] / n))
    if st["n_conf"]:
        print("  |模型margin|>=1      %.4f  (n=%d)"
              % (st["agree_conf"] / st["n_conf"], st["n_conf"]))
    if st["n_tconf"]:
        print("  |模板差|>=0.03       %.4f  (n=%d)"
              % (st["agree_tconf"] / st["n_tconf"], st["n_tconf"]))
    if st["n_both"]:
        print("  两侧都自信           %.4f  (n=%d)"
              % (st["agree_both"] / st["n_both"], st["n_both"]))
    print("  无模板字 %d" % st["no_tmpl"])

    outp = os.path.join(BASE, "work", "e77_xcheck.tsv")
    with open(outp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["rec_pos", "dc", "nc", "m_model", "m_tmpl", "agree"])
        w.writerows(rows)
    json.dump(dict(n=st["n"], agree=st["agree"] / n,
                   n_conf=st["n_conf"],
                   agree_conf=(st["agree_conf"] / st["n_conf"]) if st["n_conf"] else None,
                   n_both=st["n_both"],
                   agree_both=(st["agree_both"] / st["n_both"]) if st["n_both"] else None),
              open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("-> %s" % a.out)


if __name__ == "__main__":
    main()
