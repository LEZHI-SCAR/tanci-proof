# -*- coding: utf-8 -*-
"""B' 探针②-校验：字格映射管道一致性测试。

随机抽位置（不限异文），用 v4 重识别字格，与当年输出（重建流 = kb）比对。
一致率高 ⇒ 管道对齐可靠；低 ⇒ 切分/映射错位。
"""
import csv
import json
import os
import random
import re
import sys

import cv2
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import ocr_tyh_jie_mp as M          # noqa: E402
import jie_grid as JG               # noqa: E402
from probe_b2_dual_vote import make_rec_session, rec_batch, glyph_line_img  # noqa


def main():
    n_target = 150
    HAN = re.compile(r"[\u4e00-\u9fff]")
    from PIL import Image

    s_v4, cl_v4, in_v4 = make_rec_session(
        os.path.join(BASE, "models", "ch_PP-OCRv4_rec_infer.onnx"))
    import opencc
    cc = opencc.OpenCC("t2s")

    d = np.load(os.path.join(BASE, "work", "kbpos_map.npz"))
    mapping, refs = d["mapping"], d["refs"]
    # 重建流 kb（用于取当年字符）——直接从交付件取 kb 字（mapping 对齐）
    kb_stream = "".join(HAN.findall(
        open(r"D:\文稿夹\新书\玉釧緣-機械校對版.txt", encoding="utf-8").read()))

    pc = {}

    def page_data(page):
        if page in pc:
            return pc[page]
        pj = os.path.join(BASE, "books", "yuchuanyuan", "ocr",
                          "p%04d.json" % page)
        png = os.path.join(BASE, "books", "yuchuanyuan", "img", "s100",
                           "p%05d.png" % page)
        if not (os.path.exists(pj) and os.path.exists(png)):
            pc[page] = None
            return None
        dd = json.load(open(pj, encoding="utf-8"))
        cols = sorted(dd.get("items", []), key=lambda x: -x["ox"])
        g = np.array(Image.open(png).convert("L"))
        M.calibrate_ink(g)
        frame = M.find_frame(g)
        top, bottom, _, _ = frame
        cand = []
        for it in cols:
            x0 = int(it["ox"] - it["rx1"] / 2)
            x1 = int(it["ox"] + it["rx1"] / 2)
            st = g[top:bottom + 1, max(0, x0):x1]
            if st.size == 0 or (st < M.INK).sum() < 200:
                continue
            s0 = st[29:-24, :] if st.shape[0] > 80 else st
            if s0.size == 0:
                continue
            W0 = s0.shape[1]
            w = int(W0 * 0.8)
            xx = (W0 - w) // 2
            p_ = JG.est_pitch_acf(JG._profile(s0[:, xx:xx + w]))
            if p_ and 0.30 * W0 <= p_ <= 1.20 * W0:
                cand.append(p_)
        pitch_ref = float(np.median(cand)) if len(cand) >= 3 else None
        pc[page] = (g, frame, cols, pitch_ref)
        return pc[page]

    valid = np.where(mapping >= 0)[0]
    random.seed(1)
    picks = random.sample(list(valid), n_target * 2)
    stats = dict(n=0, same=0, t2s_same=0, empty=0, skip=0)
    samples = []
    for kb_pos in picks:
        if stats["n"] >= n_target:
            break
        rp = mapping[kb_pos]
        page, col, ch = refs[rp]
        kb = kb_stream[kb_pos]
        got = page_data(int(page))
        if got is None:
            stats["skip"] += 1
            continue
        g, frame, cols, pitch_ref = got
        if col < 0 or col >= len(cols):
            stats["skip"] += 1
            continue
        it = cols[col]
        cx0 = int(it["ox"] - it["rx1"] / 2)
        cx1 = int(it["ox"] + it["rx1"] / 2)
        top, bottom, _, _ = frame
        strip = g[max(0, top):bottom + 1, max(0, cx0):cx1]
        if strip.size == 0:
            stats["skip"] += 1
            continue
        s = strip[29:-24, :] if strip.shape[0] > 80 else strip
        if s.size == 0:
            stats["skip"] += 1
            continue
        cells = JG.split_cells(s, pitch_ref=pitch_ref)
        # ★ 完全复现当年 recognize_column 的 glyphs 过滤：
        #   txt 来自 glyphs（crop_glyph 后过滤小格），非 cells 全集
        glyph_cells = []
        for aa, bb in cells:
            c = JG.crop_glyph(s[aa:bb, :])
            if c is None or c.shape[0] < 12 or c.shape[1] < 6:
                continue
            glyph_cells.append((aa, bb))
        if ch >= len(glyph_cells):
            stats["skip"] += 1
            continue
        aa, bb = glyph_cells[ch]
        pad = max(2, (bb - aa) // 10)
        cell = s[max(0, aa - pad):bb + pad, :]
        if (cell < 150).mean() < 0.03:
            stats["skip"] += 1
            continue
        bgr = glyph_line_img(cell)
        if bgr is None:
            stats["skip"] += 1
            continue
        t4 = rec_batch(s_v4, cl_v4, in_v4, [bgr])[0][0]
        stats["n"] += 1
        if t4 == kb:
            stats["same"] += 1
        if cc.convert(t4) == kb:
            stats["t2s_same"] += 1
        if stats["n"] % 30 == 0:
            print("  %d  原样一致 %.3f  t2s一致 %.3f"
                  % (stats["n"], stats["same"] / stats["n"],
                     stats["t2s_same"] / stats["n"]), flush=True)
        if len(samples) < 15:
            samples.append(dict(kb_pos=int(kb_pos), kb=kb, v4=t4,
                                page=int(page), col=int(col), ch=int(ch)))
    n = max(1, stats["n"])
    print("=== 一致性 n=%d ===" % stats["n"])
    print("原样一致 %.3f  t2s归一后一致 %.3f  空/跳 %d"
          % (stats["same"] / n, stats["t2s_same"] / n, stats["skip"]))
    json.dump(dict(stats=stats, samples=samples),
              open(os.path.join(BASE, "work", "b2_consistency.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
