# -*- coding: utf-8 -*-
"""D-④ 模型裁决 v5：**行内 CTC 时间轴**定位 + 该位点概率比较。

★ 为什么不用单字裁图
  `_cells` 的格带与真实字形错位约半字 ⇒ 单字裁图是**残字**，
  实测通用 OCR 基线读对的只有 24.5%（与 v4 的 21% 吻合）。
  而通用模型**读整行**才是强项——原始 OCR 文本就是这么产出的。

★ v5 的判据
  对每一栏，按**原管线口径**把格带拼成 5 字行图，跑 ONNX PP-OCRv4 rec，
  取 CTC **时间轴**：
    · 每个输出字符 → 它所在的格号（= fix_cell_map 的映射，重建一致率 100%）
    · 每个目标字符 → 它的时间步 t*
  目标字「更像哪边」＝ 在时间步 t* 上
      p_dc = P(刻本字)   p_nc = P(整理本字)
  margin = p_nc - p_dc
    · argmax 命中 dc → 整讹刻正（高）
    · argmax 命中 nc → 刻讹整正（高）
    · 否则按 |margin| 分中/低层

  ★ 证据与模型读到的**同一个行图** ⇒ 与原始 OCR 文本同源，
    不再受单字裁图残字之害。

用法：python adjudicate_v5.py [--limit N] [--margin 0.0]
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "work", "d_adjudicate"))
import cv2  # noqa: E402
import jie_grid as JG  # noqa: E402
import ocr_tyh_jie_mp as M  # noqa: E402
from fix_cell_map import build_lines, load_char_list  # noqa: E402

INK = 150
H = 48
OCR_DIR = os.path.join(BASE, "books", "yuchuanyuan_ft", "ocr")
IMG_DIR = os.path.join(BASE, "books", "yuchuanyuan_ft", "img", "s100")
TARGETS = os.path.join(BASE, "work", "d_verdict_detail.tsv")
OUT_TSV = os.path.join(BASE, "work", "d_model_verdict_v5.tsv")
OUT_JSON = os.path.join(BASE, "work", "d_model_verdict_v5.json")
EPS = 1e-9


def run_rec_probs(images, rec):
    """与 M.batch_recognize 同预处理；返回每张图的 (T, C) 概率。"""
    ratios = [im.shape[1] / float(im.shape[0]) for im in images]
    order = np.argsort(np.array(ratios))
    outs = [None] * len(images)
    B = 12
    for i in range(0, len(order), B):
        sel = order[i:i + B]
        max_ratio = max(ratios[j] for j in sel)
        img_width = int(H * max_ratio)
        batch = np.zeros((len(sel), 3, H, img_width), dtype=np.float32)
        for k, j in enumerate(sel):
            im = images[j]
            h, w = im.shape[:2]
            ratio = w / float(h)
            rw = img_width if np.ceil(H * ratio) > img_width else int(np.ceil(H * ratio))
            r = cv2.resize(im, (rw, H)).astype("float32")
            r = r.transpose((2, 0, 1)) / 255.0
            batch[k, :, :, :rw] = (r - 0.5) / 0.5
        raw = rec.run(None, {rec.get_inputs()[0].name: batch})[0]
        for k, j in enumerate(sel):
            outs[j] = np.asarray(raw[k], dtype=np.float32)
    return outs, img_width


def decode_steps(prob, char_list):
    idx = prob.argmax(axis=1)
    conf = prob.max(axis=1)
    prev = -1
    seq = []
    for step, (t, c) in enumerate(zip(idx, conf)):
        if t == 0 or t == prev:
            prev = t
            continue
        prev = t
        if t < len(char_list):
            seq.append((char_list[t], int(step), float(c)))
    return seq


def map_line(seq, spans, T, img_width, rw, orig_w):
    scale = orig_w / float(rw)
    out = []
    for ch, step, cf in seq:
        x_batch = (step + 0.5) * (img_width / float(T))
        x_resized = x_batch * (rw / float(img_width))
        x_line = x_resized * scale
        cell = None
        for gi, x0, x1 in spans:
            if x0 <= x_line < x1:
                cell = gi
                break
        if cell is None:
            cell = spans[-1][0] if x_line >= spans[-1][2] else spans[0][0]
        out.append((cell, ch, step, cf))
    return out


def build_stream_index():
    """rec_pos → (page, col, txt_pos)。与 rebuild_stream_ft 同口径。"""
    import glob
    import build_ft_dataset as BFD
    idx = []
    n = 0
    for f in sorted(glob.glob(os.path.join(OCR_DIR, "p*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        page = int(d["page"])
        cols = sorted(d.get("items", []), key=lambda x: -x["ox"])
        for ci, it in enumerate(cols):
            txt = it.get("text", "") or ""
            cells = it.get("_cells", []) or []
            if not cells or not txt:
                continue
            if len(txt) > len(cells):
                continue
            for mm in BFD.HAN.finditer(txt):
                gi = mm.start()
                if gi >= len(cells):
                    break
                idx.append((page, ci, gi))
                n += 1
    return idx, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--margin", type=float, default=0.0)
    ap.add_argument("--out-tsv", default=OUT_TSV)
    ap.add_argument("--out-json", default=OUT_JSON)
    a = ap.parse_args()
    t0 = time.time()
    M.INK = INK

    char_list = load_char_list()
    cls_of = {c: i for i, c in enumerate(char_list)}
    rec = M.get_rec()
    print("字符表 %d 项｜模型就绪" % len(char_list), flush=True)

    print("[1/4] 建立全局流索引 ...", flush=True)
    sidx, n_stream = build_stream_index()
    print("      流 %d 字" % n_stream, flush=True)

    print("[2/4] 读目标 ...", flush=True)
    tgt = defaultdict(list)
    with open(TARGETS, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rp = int(r["rec_pos"])
            if rp >= len(sidx):
                continue
            page, ci, tp = sidx[rp]
            tgt[(page, ci)].append((tp, rp, r["dc"], r["np"], r["conf"]))
    print("      目标 %d 条｜涉及栏 %d" % (sum(len(v) for v in tgt.values()), len(tgt)),
          flush=True)

    print("[3/4] 逐栏推理 ...", flush=True)
    files = sorted((f for f in os.listdir(OCR_DIR)
                    if f.startswith("p") and f.endswith(".json")),
                   key=lambda x: int(x[1:5]))
    if a.limit:
        files = files[:a.limit]
    st = Counter()
    rows = []
    n_col = 0
    pmax_seen = 0.0
    for fi, fn in enumerate(files):
        d = json.load(open(os.path.join(OCR_DIR, fn), encoding="utf-8"))
        page = int(d["page"])
        top, bottom = d["frame"][0], d["frame"][1]
        cols = sorted(d.get("items", []), key=lambda x: -x["ox"])
        g = None
        for ci, it in enumerate(cols):
            tg = tgt.get((page, ci))
            if not tg:
                continue
            cells = it.get("_cells") or []
            txt = it.get("text") or ""
            if not cells or not txt:
                continue
            if g is None:
                g = np.array(Image.open(os.path.join(IMG_DIR, "p%05d.png" % page)).convert("L"))
            x0, x1 = it.get("_x0"), it.get("_x1")
            if x0 is None:
                x0 = int(it["ox"] - it["rx1"] / 2)
                x1 = int(it["ox"] + it["rx1"] / 2)
            strip = g[top:bottom + 1, max(0, x0):x1]
            s = strip[29:-24, :] if strip.shape[0] > 80 else strip
            if s.size == 0:
                continue
            n_col += 1
            glyphs = []
            for (aa, bb) in cells:
                c = JG.crop_glyph(s[aa:bb, :])
                if c is None or c.shape[0] < 12 or c.shape[1] < 6:
                    continue
                glyphs.append(c)
            if not glyphs:
                continue
            lines = build_lines(glyphs)
            imgs = [im for im, _ in lines]
            probs, img_width = run_rec_probs(imgs, rec)
            # 还原字符序列（含时间步）
            seq_all = []
            for li, (im, spans) in enumerate(lines):
                prob = probs[li]
                if prob is None:
                    continue
                T = prob.shape[0]
                ratio = im.shape[1] / float(im.shape[0])
                rw = int(np.ceil(H * ratio))
                if rw > img_width:
                    rw = img_width
                seq = decode_steps(prob, char_list)
                seq_all.append((prob, map_line(seq, spans, T, img_width, rw, im.shape[1])))
            flat = []
            for prob, lst in seq_all:
                for item in lst:
                    flat.append((prob, item))
            for (tp, rp, dc, nc, conf) in tg:
                if tp >= len(flat):
                    st["target_not_found"] += 1
                    continue
                prob, (cell, ch, step, cf) = flat[tp]
                pmax_seen = max(pmax_seen, float(prob.max()))
                i_dc = cls_of.get(dc)
                i_nc = cls_of.get(nc)
                if i_dc is None or i_nc is None:
                    st["label_bad"] += 1
                    continue
                p_dc = float(prob[step, i_dc])
                p_nc = float(prob[step, i_nc])
                margin = p_nc - p_dc
                if ch == dc:
                    verdict, level = "整讹刻正", "高(argmax=刻本原字)"
                elif ch == nc:
                    verdict, level = "刻讹整正", "高(argmax=整理本正字)"
                elif abs(margin) >= a.margin and a.margin > 0:
                    verdict = "刻讹整正" if margin > 0 else "整讹刻正"
                    level = "中(margin=%.3f)" % margin
                else:
                    verdict, level = "待人工", "低(margin=%.3f)" % margin
                st["n"] += 1
                st["verdict_" + verdict] += 1
                st["level_" + level.split("(")[0]] += 1
                rows.append([rp, dc, nc, ch, round(p_dc, 6), round(p_nc, 6),
                             round(margin, 6), verdict, level, conf])
        if (fi + 1) % 200 == 0:
            print("  页 %d/%d  已裁决 %d  (%.0fs)" % (fi + 1, len(files), st["n"],
                                                    time.time() - t0), flush=True)

    print("[4/4] 汇总 ...", flush=True)
    n = max(1, st["n"])
    print("=== D-④ v5 裁决 n=%d ===" % st["n"])
    for k in ("刻讹整正", "整讹刻正", "待人工"):
        print("  %-8s %6d（%.4f）" % (k, st["verdict_" + k], st["verdict_" + k] / n))
    for lv in ("高", "中", "低"):
        if st["level_" + lv]:
            print("  置信层 %s：%d（%.4f）" % (lv, st["level_" + lv],
                                           st["level_" + lv] / n))
    print("  概率最大值观测：%.4f（应≈1 说明已是 softmax）" % pmax_seen)
    print("  其他：", {k: v for k, v in st.items() if k.startswith("target")})

    with open(a.out_tsv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["rec_pos", "dc", "nc", "argmax", "p_dc", "p_nc", "margin",
                    "verdict", "level", "model_conf"])
        w.writerows(rows)
    json.dump(dict(n=st["n"],
                   verdict={k: st["verdict_" + k] for k in
                            ("刻讹整正", "整讹刻正", "待人工")},
                   levels={lv: st["level_" + lv] for lv in ("高", "中", "低")},
                   margin_gate=a.margin, evidence="line-ctc-timeslice",
                   elapsed_sec=round(time.time() - t0, 1)),
              open(a.out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("-> %s（耗时 %.0fs）" % (a.out_tsv, time.time() - t0))


if __name__ == "__main__":
    main()
