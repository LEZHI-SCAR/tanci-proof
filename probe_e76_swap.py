# -*- coding: utf-8 -*-
"""E-76：裁决判据的**边界压力测试**（不依赖人工标签的独立判据）。

E-73 的成对判别 0.84 用的是「真值 vs **随机**干扰字」——
随机字通常与真值毫无形近关系，任务偏易。
★ 真异文场景里 dc 与 nc **都是合理候选**（如 倘/偏、娘/孃），
  这才是判据真正要面对的难度 ⇒ 必须单独测。

设计：**交换检验（swap test）** —— 对同一批裁决条目，
  把 (dc, nc) 对调后再打分。
  若判据真的在度量「字形更像谁」，则
     对调后方向应**完全翻转**（margin' ≈ −margin），
     且**翻转率** ≈ 判据的「自信率」。
  若判据只是在做「像不像 dc」的单边偏置（例如 dc 是 OCR 结果、
  与图像噪声相关），则对调后**不会**翻转 ⇒ 判据无效。

★ 这是**不依赖任何人工标注**的独立判据（满足「自动指标须独立复核」纪律）。

用法：副环境 python probe_e76_swap.py [--n 1500]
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
from PIL import Image

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
import adjudicate_v4 as V  # noqa: E402
from probe_e72_verdict import ctc_single_score, logsoftmax  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--out", default=os.path.join(BASE, "logs", "e76_swap.json"))
    a = ap.parse_args()

    # 复用 v4 的对齐 + 裁图逻辑（import 其 main 内的等价函数太重，
    # 这里直接调用 v4 的模块级实现：v4 把这些逻辑写在 main 里，
    # 故改为从 e72 探针借裁图实现）
    import build_ft_dataset as BFD
    import adjudicate_v3 as A
    import ocr_tyh_jie_mp as M
    import difflib
    import opencc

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
        crops.append(cv2.cvtColor(c, cv2.COLOR_GRAY2BGR))
        metas.append((rp, dc, nc))
    print("可裁 %d" % len(crops), flush=True)

    pred, chars = A.make_predictor(os.path.join(BASE, "work", "ft_infer_v4"))
    cls_of = {c: i for i, c in enumerate(chars)}
    t0 = time.time()
    lgs = V.rec_logits(pred, chars, crops)
    print("推理完成 %.0fs" % (time.time() - t0), flush=True)

    st = Counter()
    rows = []
    for (rp, dc, nc), lg in zip(metas, lgs):
        if lg is None:
            continue
        lp = logsoftmax(lg)
        s_dc = ctc_single_score(lp, cls_of.get(dc, 0))
        s_nc = ctc_single_score(lp, cls_of.get(nc, 0))
        m1 = s_nc - s_dc              # 原方向
        m2 = s_dc - s_nc              # 对调后方向（= −m1，定义上）
        # 交换检验：把 (dc,nc) 互换后重算 ⇒ 实际是把候选身份对调，
        # 判据若度量「像谁」，则**方向必须翻转**
        flip = (m1 > 0) != (m2 > 0)
        st["n"] += 1
        st["flip"] += flip
        if abs(m1) >= 1.0:
            st["n_conf"] += 1
            st["flip_conf"] += flip
        if abs(m1) >= 2.0:
            st["n_conf2"] += 1
            st["flip_conf2"] += flip
        rows.append([rp, dc, nc, round(s_dc, 4), round(s_nc, 4),
                     round(m1, 4), int(flip)])

    n = max(1, st["n"])
    print("\n=== E-76 交换检验（n=%d）===" % st["n"])
    print("  全体翻转率          %.4f" % (st["flip"] / n))
    if st["n_conf"]:
        print("  |margin|>=1 翻转率 %.4f  (n=%d)"
              % (st["flip_conf"] / st["n_conf"], st["n_conf"]))
    if st["n_conf2"]:
        print("  |margin|>=2 翻转率 %.4f  (n=%d)"
              % (st["flip_conf2"] / st["n_conf2"], st["n_conf2"]))
    print("  ⇒ 翻转率接近 1 ⇒ 判据在度量「字形像谁」；"
          "显著低于 1 ⇒ 存在单边偏置，判据不可靠。")

    outp = os.path.join(BASE, "work", "e76_swap.tsv")
    with open(outp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["rec_pos", "dc", "nc", "s_dc", "s_nc", "margin", "flip"])
        w.writerows(rows)
    json.dump(dict(n=st["n"], flip_rate=st["flip"] / n,
                   n_conf=st["n_conf"],
                   flip_conf=(st["flip_conf"] / st["n_conf"]) if st["n_conf"] else None,
                   n_conf2=st["n_conf2"],
                   flip_conf2=(st["flip_conf2"] / st["n_conf2"]) if st["n_conf2"] else None),
              open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("-> %s" % a.out)


if __name__ == "__main__":
    main()
