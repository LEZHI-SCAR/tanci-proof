# -*- coding: utf-8 -*-
"""D-② 模型裁决器 v3（新产物域内重对齐，绕开历史三域错位）。

背景教训：dual TSV 的 kb_pos 与旧产物流/交付件流/新产物流均不同域
（偏移随位置增长），跨域映射不可靠。v3 直接在 yuchuanyuan_ft 新域：
  1) rebuild_stream_ft() 重建新流（refs+cells_map 自带）；
  2) 与 1987 整理本（s2t）重跑同款 4-gram+LIS+difflib 对齐；
  3) replace 段 = 纠错样本（dc=新OCR字, nc=整理本正字）；
     R1 重筛：s2t(dc)==nc ⇒ 纯简繁差（③已裁决类），跳过；
     其余 = 真异文候选 ⇒ 裁决对象；
  4) 裁图（与训练集完全同口径）→ 分块双模型推理（ft_best × v4）；
  5) 输出 work/d_model_verdict.tsv/.json（新域位置+ctx）。

用法：副环境 python adjudicate_v3.py [--limit N] [--chunk 20000]
"""
import argparse
import csv
import json
import math
import os
import sys
from collections import Counter

import cv2
import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
import opencc                                      # noqa: E402
import build_ft_dataset as BFD                     # noqa: E402
import ocr_tyh_jie_mp as M                         # noqa: E402

DICT = os.path.join(BASE, "paddleocr_repo", "ppocr", "utils", "ppocr_keys_v1.txt")
IMGW, IMGH = 320, 48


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
    """官方 resize_norm_img_chinese 口径，填充 0。img: HWC BGR uint8。"""
    h, w = img.shape[:2]
    ratio = w * 1.0 / h
    imgW_eff = int(IMGH * max(IMGW * 1.0 / IMGH, ratio))
    resized_w = imgW_eff if math.ceil(IMGH * ratio) > imgW_eff else \
        int(math.ceil(IMGH * ratio))
    rs = cv2.resize(img, (resized_w, IMGH)).astype("float32")
    rs = rs.transpose((2, 0, 1)) / 255.0
    rs = (rs - 0.5) / 0.5
    pad = np.zeros((3, IMGH, imgW_eff), dtype=np.float32)
    pad[:, :, 0:resized_w] = rs
    return pad


def rec_all(pred, chars, images, batch_size=48):
    results = [""] * len(images)
    keyed = {}
    for j, im in enumerate(images):
        keyed.setdefault(norm_img(im).shape[2], []).append((j, im))
    inp_name = pred.get_input_names()[0]
    out_name = pred.get_output_names()[0]
    in_h = pred.get_input_handle(inp_name)
    out_h = pred.get_output_handle(out_name)
    for W, items in keyed.items():
        for i in range(0, len(items), batch_size):
            sel = items[i:i + batch_size]
            blob = np.stack([norm_img(im) for _, im in sel])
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


def build_cropper():
    """返回 crop(rec_pos) -> (gray crop or None)，页图/frame/JSON 按页缓存。"""
    pc_g, pc_f, pc_j = {}, {}, {}

    def crop(rp):
        page, col, gi = BFD.__dict__ and None or None  # placeholder
        return None
    return crop  # 占位，实际逻辑在 main 内实现（需 refs/cells_map）


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=20000)
    a = ap.parse_args()

    # ---- 1) 新域重建 + 对齐（与 build_ft_dataset 完全同口径） ----
    rec, refs, cells_map, npages = BFD.rebuild_stream_ft()
    print("新流 %d 字（%d 页）" % (len(rec), npages), flush=True)
    np_flat = open(BFD.NP_TEXT, encoding="utf-8").read()
    np_han = "".join(BFD.HAN.findall(np_flat))
    cc = opencc.OpenCC("s2t")
    np_t = cc.convert(np_han)
    print("整理本流 %d 字" % len(np_t), flush=True)

    u_kb = BFD.uniq4_index(rec)
    u_np = BFD.uniq4_index(np_t)
    both = set(u_kb) & set(u_np)
    chain = BFD.lis_chain([(u_kb[g], u_np[g]) for g in both])
    print("锚链 %d / %d = %.2f%%" % (len(chain), len(both),
                                     100.0 * len(chain) / max(1, len(both))),
          flush=True)

    N, ERRRUN_MAX, GAP_MAX = BFD.N, BFD.ERRRUN_MAX, BFD.GAP_MAX
    subs = []                                   # (rec_pos, dc, nc)
    n_equal = 0
    for k in range(len(chain) - 1):
        (a1, b1), (a2, b2) = chain[k], chain[k + 1]
        for t in range(N):
            if a1 + t < len(rec) and b1 + t < len(np_t) and \
                    rec[a1 + t] == np_t[b1 + t]:
                n_equal += 1
        sd = rec[a1 + N:a2]
        ss = np_t[b1 + N:b2]
        if not sd and not ss:
            continue
        if max(len(sd), len(ss)) > GAP_MAX:
            continue
        sm = BFD.difflib.SequenceMatcher(None, sd, ss, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                n_equal += (j2 - j1)
                continue
            if tag != "replace":
                continue
            bd, bs = sd[i1:i2], ss[j1:j2]
            L = BFD.longest_unequal_run(bd, bs) if len(bd) == len(bs) else 999
            if L > ERRRUN_MAX or (len(bd) != len(bs) and min(len(bd), len(bs)) > 6):
                continue
            m = min(len(bd), len(bs))
            for t in range(m):
                rp = a1 + N + i1 + t
                subs.append((rp, bd[t], bs[t]))
    print("replace 候选 %d（equal %d）" % (len(subs), n_equal), flush=True)

    # R1 重筛：纯简繁差跳过
    target = [(rp, dc, nc) for rp, dc, nc in subs if cc.convert(dc) != nc]
    print("R1 后真异文候选 %d" % len(target), flush=True)
    if a.limit:
        target = target[:a.limit]

    # ---- 2) 裁图（与训练集完全同口径）+ 分块推理 ----
    dict_chars = set(open(DICT, encoding="utf-8").read().split())
    pred_ft, ch_ft = make_predictor(os.path.join(BASE, "work", "ft_infer_best"))
    pred_v4, ch_v4 = make_predictor(os.path.join(BASE, "work", "ft_infer_v4"))
    print("推理模型就绪", flush=True)

    pc_g, pc_f, pc_j = {}, {}, {}
    skipped = Counter()

    def page_img(page):
        if page not in pc_g:
            png = os.path.join(BASE, "books", "yuchuanyuan_ft", "img", "s100",
                               "p%05d.png" % page)
            # ★ 修正：`__import__("PIL.Image", fromlist=["Image"])` 已返回
            #   **PIL.Image 模块本身**（fromlist 非空），不能再取 `.Image`。
            if os.path.exists(png):
                from PIL import Image
                pc_g[page] = np.array(Image.open(png).convert("L"))
            else:
                pc_g[page] = None
            if pc_g[page] is not None:
                M.calibrate_ink(pc_g[page])
                pc_f[page] = M.find_frame(pc_g[page])
        return pc_g.get(page)

    def page_json(page):
        if page not in pc_j:
            pj = os.path.join(BASE, "books", "yuchuanyuan_ft", "ocr",
                              "p%04d.json" % page)
            pc_j[page] = json.load(open(pj, encoding="utf-8"))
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

    st = dict(n=0, ft_np=0, ft_dc=0, v4_np=0, v4_dc=0,
              any_np=0, both_dc=0, disagree=0, skip=0)
    out_rows = []
    head_out = ["rec_pos", "dc", "nc", "pred_ft", "pred_v4"]

    def flush_chunk(crops, metas):
        if not crops:
            return
        t_ft = rec_all(pred_ft, ch_ft, crops)
        t_v4 = rec_all(pred_v4, ch_v4, crops)
        for (rp, dc, nc), a_ft, a_v4 in zip(metas, t_ft, t_v4):
            ft_np, ft_dc = a_ft == nc, a_ft == dc
            v4_np, v4_dc = a_v4 == nc, a_v4 == dc
            st["n"] += 1
            st["ft_np"] += ft_np; st["ft_dc"] += ft_dc
            st["v4_np"] += v4_np; st["v4_dc"] += v4_dc
            st["any_np"] += (ft_np or v4_np)
            st["both_dc"] += (ft_dc and v4_dc)
            st["disagree"] += (a_ft != a_v4)
            out_rows.append([rp, dc, nc, a_ft, a_v4])
        if st["n"] % 20000 < len(crops):
            print("  已裁决 %d" % st["n"], flush=True)

    crops, metas = [], []
    for rp, dc, nc in target:
        if nc not in dict_chars or len(nc) != 1 or len(dc) != 1:
            skipped["label_bad"] += 1
            continue
        crop = crop_at(rp)
        if crop is None:
            skipped["crop_fail"] += 1
            continue
        crops.append(cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR))
        metas.append((rp, dc, nc))
        if len(crops) >= a.chunk:
            flush_chunk(crops, metas)
            crops, metas = [], []
    flush_chunk(crops, metas)

    n = max(1, st["n"])
    print("=== 裁决 n=%d skip=%d ===" % (st["n"], sum(skipped.values())))
    print("ft: 刻讹整正 %.3f / 整讹刻正 %.3f" % (st["ft_np"] / n, st["ft_dc"] / n))
    print("v4: 刻讹整正 %.3f / 整讹刻正 %.3f" % (st["v4_np"] / n, st["v4_dc"] / n))
    print("任一模型→整 %.3f | 双模型均→刻 %.3f | 分歧 %.3f"
          % (st["any_np"] / n, st["both_dc"] / n, st["disagree"] / n))
    print("skipped:", dict(skipped))
    with open(os.path.join(BASE, "work", "d_model_verdict.tsv"), "w",
              encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(head_out)
        for row in out_rows:
            w.writerow(row)
    json.dump(st, open(os.path.join(BASE, "work", "d_model_verdict.json"),
                       "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("-> work/d_model_verdict.tsv")


if __name__ == "__main__":
    main()
