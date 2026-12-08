# -*- coding: utf-8 -*-
"""B' 探针② 最终版：字格级双 rec 模型投票（v4 简 × v3 繁）。

走刻本管线 proven 路径：crop_glyph → to_line_image → ONNX rec session 直推
（绕开 RapidOCR det——单字图 det 不可靠，实测教训）。
对照答案：1987 整理本侧正字（校记 sub 条目）。

用法：副环境  probe_b2_dual_vote.py --n 300
"""
import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import ocr_tyh_jie_mp as M          # noqa: E402  (INK, find_frame, to_line_image)
import jie_grid as JG               # noqa: E402  (split_cells, crop_glyph)

H48 = 48


def make_rec_session(path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    meta = s.get_modelmeta()
    raw = dict(meta.custom_metadata_map).get("character")
    char_list = ["blank"] + raw.splitlines() + [" "]
    inp = s.get_inputs()[0].name
    return s, char_list, inp


def rec_batch(session, char_list, inpname, images, batch_size=16):
    """batch_recognize 的可换 session 版。images: BGR H=48 行图列表。"""
    results = [("", 0.0)] * len(images)
    ratios = [im.shape[1] / float(im.shape[0]) for im in images]
    order = np.argsort(np.array(ratios))
    for i in range(0, len(order), batch_size):
        sel = order[i:i + batch_size]
        max_ratio = max(ratios[j] for j in sel)
        img_width = int(H48 * max_ratio)
        batch = np.zeros((len(sel), 3, H48, img_width), dtype=np.float32)
        for k, j in enumerate(sel):
            im = images[j]
            h, w = im.shape[:2]
            r = w / float(h)
            nw = max(1, min(img_width, int(round(H48 * r))))
            rs = cv2.resize(im, (nw, H48)).astype(np.float32)
            batch[k, :, :, :nw] = rs.transpose(2, 0, 1) / 255.0
            if nw < img_width:
                batch[k, :, :, nw:] = 1.0
        out = session.run(None, {inpname: batch})[0]
        out = out.argmax(axis=2)
        for k, j in enumerate(sel):
            seq = out[k]
            chars, conf = [], []
            last = -1
            for idx in seq:
                if idx != last and idx < len(char_list) and idx > 0:
                    chars.append(char_list[idx])
                last = idx
            results[j] = ("".join(chars).strip(), 0.0)
    return results


def glyph_line_img(gray_cell):
    """单字 -> BGR 行图（复用管线 proven 路径）。"""
    g = JG.crop_glyph(gray_cell)
    if g is None or g.shape[0] < 12 or g.shape[1] < 6:
        return None
    im = M.to_line_image([g])
    if im is None:
        return None
    return cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    import re
    HAN = re.compile(r"[\u4e00-\u9fff]")
    from PIL import Image

    s_v4, cl_v4, in_v4 = make_rec_session(
        os.path.join(BASE, "models", "ch_PP-OCRv4_rec_infer.onnx"))
    s_cht, cl_cht, in_cht = make_rec_session(
        os.path.join(BASE, "models", "chinese_cht_PP-OCRv3_rec_infer.onnx"))
    print("两个 rec session 就绪（v4 字典 %d / cht 字典 %d）"
          % (len(cl_v4), len(cl_cht)))

    d = np.load(os.path.join(BASE, "work", "kbpos_map.npz"))
    mapping, refs = d["mapping"], d["refs"]

    rows = []
    with open(os.path.join(BASE, "work", "ycy1987_dual_yiwen_detail.tsv"),
              encoding="utf-8") as f:
        r = csv.reader(f, delimiter="\t")
        next(r)
        for row in r:
            if row[1] == "sub" and len(row[3]) == 1 and len(row[4]) == 1:
                rows.append((int(row[2]), row[3], row[4]))
    import random
    random.seed(a.seed)
    random.shuffle(rows)

    # 页缓存：页图 + frame + 产物栏几何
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
        # ★ 复现当年 pitch_ref（页内多栏 ACF 投票中位数，E-61）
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

    stats = dict(v4_ok=0, cht_ok=0, both_ok=0, both_bad=0, skip=0, n=0)
    detail = []
    for kb_pos, dc, nc in rows:
        if stats["n"] >= a.n:
            break
        rp = mapping[kb_pos]
        if rp < 0:
            stats["skip"] += 1
            continue
        page, col, ch = refs[rp]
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
        s = strip[29:-24, :] if strip.shape[0] > 80 else strip   # 去上下框线（当年口径）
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
        tc = rec_batch(s_cht, cl_cht, in_cht, [bgr])[0][0]
        o4 = 1 if t4 == nc else 0
        oc = 1 if tc == nc else 0
        stats["n"] += 1
        stats["v4_ok"] += o4
        stats["cht_ok"] += oc
        stats["both_ok"] += o4 and oc
        stats["both_bad"] += (not o4) and (not oc)
        detail.append(dict(kb_pos=kb_pos, kb=dc, np=nc, v4=t4, cht=tc,
                           page=int(page), col=int(col), ch=int(ch)))
        if stats["n"] % 50 == 0:
            print("  %d/%d  v4对 %.3f  cht对 %.3f"
                  % (stats["n"], a.n, stats["v4_ok"] / stats["n"],
                     stats["cht_ok"] / stats["n"]), flush=True)

    n = max(1, stats["n"])
    print("=== 结果 n=%d ===" % stats["n"])
    print("v4  正确率 %.4f" % (stats["v4_ok"] / n))
    print("cht 正确率 %.4f" % (stats["cht_ok"] / n))
    print("双对 %.3f  双错 %.3f  跳过 %d"
          % (stats["both_ok"] / n, stats["both_bad"] / n, stats["skip"]))
    print("投票增益（cht 对而 v4 错） %.4f"
          % ((stats["cht_ok"] - stats["both_ok"]) / n))
    json.dump(dict(stats=stats, detail=detail),
              open(os.path.join(BASE, "work", "b2_dual_vote_result.json"),
                   "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("-> work/b2_dual_vote_result.json")


if __name__ == "__main__":
    main()
