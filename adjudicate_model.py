# -*- coding: utf-8 -*-
"""D-② 模型裁决器 v2（inference 版）：ft_best(微调) × v4(基线) 双模型对比裁决。

关键口径（与训练集 build_ft_dataset.py 完全一致，v2 修正）：
  裁图 = 原始字格条带 g[band_top+aa : band_top+bb, x0:x1]（整栏宽），
  **不做** crop_glyph/to_line_image 二次渲染——训练模型见的就是这种图。
预处理 = 官方 resize_norm_img_chinese（宽 320，0 填充）。

对 work/d_ruled_v0.tsv 的 uncertain sub 条目裁决，三分类：
  ft==np ⇒ 刻讹整正证据；v4==np 交叉确认
  ft==dc 且 v4==dc ⇒ 整讹刻正证据
  其他 ⇒ 待人工/LLM
输出 work/d_model_verdict.tsv / .json。

用法：副环境 python adjudicate_model.py [--limit N]
"""
import argparse
import csv
import json
import math
import os
import sys

import cv2
import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
import ocr_tyh_jie_mp as M          # noqa: E402

H48 = 320, 48                       # (imgW_max, imgH) —— 官方 v4 口径
DICT = os.path.join(BASE, "paddleocr_repo", "ppocr", "utils", "ppocr_keys_v1.txt")


def make_predictor(model_dir):
    import paddle.inference as pi
    cfg = pi.Config(os.path.join(model_dir, "inference.json"),
                    os.path.join(model_dir, "inference.pdiparams"))
    cfg.set_cpu_math_library_num_threads(8)
    pred = pi.create_predictor(cfg)
    chars = ["blank"] + open(DICT, encoding="utf-8").read().splitlines() + [" "]
    return pred, chars


def ctc_decode(idx_seq, chars):
    chars_out, last = [], -1
    for idx in idx_seq:
        if idx != last and 0 < idx < len(chars):
            chars_out.append(chars[idx])
        last = idx
    return "".join(chars_out).strip()


def norm_img(img):
    """官方 resize_norm_img_chinese 口径。填充值 0（中性灰）。"""
    imgC, imgH, imgW = 3, H48[1], H48[0]
    h, w = img.shape[:2]
    ratio = w * 1.0 / h
    imgW_eff = int(imgH * max(imgW * 1.0 / imgH, ratio))
    resized_w = imgW_eff if math.ceil(imgH * ratio) > imgW_eff else \
        int(math.ceil(imgH * ratio))
    rs = cv2.resize(img, (resized_w, imgH)).astype("float32")
    rs = rs.transpose((2, 0, 1)) / 255.0
    rs = (rs - 0.5) / 0.5
    pad = np.zeros((imgC, imgH, imgW_eff), dtype=np.float32)
    pad[:, :, 0:resized_w] = rs
    return pad


def rec_all(pred, chars, images, batch_size=32):
    """按归一化宽度分组批量推理，返回与 images 等长的文本列表。"""
    results = [""] * len(images)
    keyed = {}
    for j, im in enumerate(images):
        ni = norm_img(im)
        keyed.setdefault(ni.shape[2], []).append((j, ni))
    inp_name = pred.get_input_names()[0]
    out_name = pred.get_output_names()[0]
    in_h = pred.get_input_handle(inp_name)
    out_h = pred.get_output_handle(out_name)
    for W, items in keyed.items():
        for i in range(0, len(items), batch_size):
            sel = items[i:i + batch_size]
            blob = np.stack([ni for _, ni in sel])
            in_h.reshape(blob.shape)
            in_h.copy_from_cpu(blob)
            pred.run()
            raw = out_h.copy_to_cpu()
            if raw.ndim == 3:
                arr = raw.argmax(axis=2)
            elif raw.ndim == 2:
                arr = raw[:, 0] if raw.shape[1] == 1 else raw.argmax(axis=1)
            else:
                arr = raw.reshape(1, -1)
            for k, (j, _) in enumerate(sel):
                results[j] = ctc_decode(np.atleast_1d(arr[k]), chars)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from PIL import Image

    pred_ft, ch_ft = make_predictor(os.path.join(BASE, "work", "ft_infer_best"))
    pred_v4, ch_v4 = make_predictor(os.path.join(BASE, "work", "ft_infer_v4"))
    print("两个推理模型就绪（ft_best × v4）", flush=True)

    d = np.load(os.path.join(BASE, "work", "kbpos_map.npz"))
    mapping, refs = d["mapping"], d["refs"]

    rows = []
    with open(os.path.join(BASE, "work", "d_ruled_v0.tsv"), encoding="utf-8") as f:
        r = csv.reader(f, delimiter="\t")
        head = next(r)
        for row in r:
            if row[-2] == "sub" and row[-1].startswith("uncertain") and \
                    len(row[3]) == 1 and len(row[4]) == 1:
                rows.append(row)
    if a.limit:
        rows = rows[:a.limit]
    print("待裁决 %d 条" % len(rows), flush=True)

    pc_g, pc_f, pc_j = {}, {}, {}

    def page_img(page):
        if page not in pc_g:
            png = os.path.join(BASE, "books", "yuchuanyuan_ft", "img", "s100",
                               "p%05d.png" % page)
            pc_g[page] = np.array(Image.open(png).convert("L")) \
                if os.path.exists(png) else None
            if pc_g[page] is not None:
                M.calibrate_ink(pc_g[page])
                pc_f[page] = M.find_frame(pc_g[page])
        return pc_g.get(page)

    def page_cols(page):
        if page not in pc_j:
            pj = os.path.join(BASE, "books", "yuchuanyuan_ft", "ocr",
                              "p%04d.json" % page)
            dd = json.load(open(pj, encoding="utf-8"))
            pc_j[page] = sorted(dd.get("items", []), key=lambda x: -x["ox"])
        return pc_j[page]

    # ---- 第一遍：收集裁图（与训练集完全同口径） ----
    crops, keep_rows = [], []
    stats = dict(skip=0)
    for row in rows:
        kb_pos = int(row[2])
        rp = mapping[kb_pos]
        if rp < 0:
            stats["skip"] += 1
            continue
        page, col, ch = refs[rp]
        page = int(page)
        g = page_img(page)
        if g is None:
            stats["skip"] += 1
            continue
        cols = page_cols(page)
        if col >= len(cols):
            stats["skip"] += 1
            continue
        cells = cols[col].get("_cells", [])
        if ch >= len(cells):
            stats["skip"] += 1
            continue
        aa, bb = cells[ch]
        if bb - aa < 12:
            stats["skip"] += 1
            continue
        it = cols[col]
        x0 = int(it["ox"] - it["rx1"] / 2)
        x1 = int(it["ox"] + it["rx1"] / 2)
        top, bottom, _, _ = pc_f[page]
        band_top = top + 29
        crop = g[band_top + aa:band_top + bb, max(0, x0):x1]
        if crop.size == 0 or (crop < 150).mean() < 0.03:
            stats["skip"] += 1
            continue
        crops.append(cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR))
        keep_rows.append(row)
        if len(crops) % 20000 == 0:
            print("  已裁 %d" % len(crops), flush=True)
    print("裁图 %d / 跳 %d" % (len(crops), stats["skip"]), flush=True)

    # ---- 第二遍：双模型批量推理 ----
    t_ft = rec_all(pred_ft, ch_ft, crops)
    t_v4 = rec_all(pred_v4, ch_v4, crops)
    print("推理完成", flush=True)

    n = max(1, len(keep_rows))
    st = dict(n=len(keep_rows), skip=stats["skip"],
              ft_np=0, ft_dc=0, v4_np=0, v4_dc=0,
              any_np=0, both_dc=0, disagree=0)
    for row, a_ft, a_v4 in zip(keep_rows, t_ft, t_v4):
        dc, nc = row[3], row[4]
        ft_np, ft_dc = a_ft == nc, a_ft == dc
        v4_np, v4_dc = a_v4 == nc, a_v4 == dc
        st["ft_np"] += ft_np; st["ft_dc"] += ft_dc
        st["v4_np"] += v4_np; st["v4_dc"] += v4_dc
        st["any_np"] += (ft_np or v4_np)
        st["both_dc"] += (ft_dc and v4_dc)
        st["disagree"] += (a_ft != a_v4)
    out = [row[:7] + [a_ft, a_v4]
           for row, a_ft, a_v4 in zip(keep_rows, t_ft, t_v4)]
    print("=== 裁决 n=%d ===" % st["n"])
    print("ft: 刻讹整正 %.3f / 整讹刻正 %.3f" % (st["ft_np"] / n, st["ft_dc"] / n))
    print("v4: 刻讹整正 %.3f / 整讹刻正 %.3f" % (st["v4_np"] / n, st["v4_dc"] / n))
    print("任一模型→整 %.3f | 双模型均→刻 %.3f | 分歧 %.3f"
          % (st["any_np"] / n, st["both_dc"] / n, st["disagree"] / n))
    with open(os.path.join(BASE, "work", "d_model_verdict.tsv"), "w",
              encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(head[:7] + ["pred_ft", "pred_v4"])
        for row in out:
            w.writerow(row)
    json.dump(st, open(os.path.join(BASE, "work", "d_model_verdict.json"),
                       "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("-> work/d_model_verdict.tsv")


if __name__ == "__main__":
    main()
