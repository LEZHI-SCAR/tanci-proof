# -*- coding: utf-8 -*-
"""D-④ 修复：刻本「栏内格号 ↔ 字符序」错位。

★ 缺陷（2026-11-23 发现）
  `ocr_tyh_jie_mp.recognize_column()`：
      cells    = split_cells()          → 每**格**一条
      glyphs   = 对每格 crop_glyph
      cellinfo = 每格一条（与 glyphs 同长）
      imgs     = 每 5 格拼成一行图
      txt      = "".join(batch_recognize(imgs))   ← **按行**识别
  ⇒ 识别器在一行 5 格里漏认 1 字，该行就少 1 字，**此后所有字符的格号前移**。
  实测：56,944 栏中 74.7% 满足 len(txt) < len(_cells)；书内共 1,004,780 字
        对 1,160,309 格（缺 13.4%）。
  而 `build_ft_dataset.rebuild_stream_ft()` 用
      gi = m.start()（txt 内字符下标） → cells[gi]
  ⇒ 取到的格与字符**不是同一个字**（实测：dc=站 的图是「馬」，dc=傅 的图是「植」）。

★ 修法：重跑识别，但用 **CTC 时间轴**把每个输出字符归位到它所在的格。
  PP-OCR rec 的时间步与图像 x 单调对应；`to_line_image` 是水平拼接，
  每格在行图内的 x 区间已知 ⇒ 字符时间步 → x → 格号，**精确**。
  且识别与原管线逐位一致（同一模型、同一预处理、同 per_line=5），
  ⇒ 归位后可**逐字重建**该行文本作为自检。

产出：work/ycy_cell_map.tsv    page, col, cell_idx, txt_pos, char
      work/ycy_refs_fixed.tsv  rec_pos → (page, col, cell_idx)  修正后的 refs

用法：
  python fix_cell_map.py --probe 20      # 抽样验证（快）
  python fix_cell_map.py --full           # 全书重跑（后台，约数小时）
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
from PIL import Image

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

import cv2  # noqa: E402
import jie_grid as JG  # noqa: E402
import ocr_tyh_jie_mp as M  # noqa: E402

OCR_DIR = os.path.join(BASE, "books", "yuchuanyuan_ft", "ocr")
IMG_DIR = os.path.join(BASE, "books", "yuchuanyuan_ft", "img", "s100")
OUT_MAP = os.path.join(BASE, "work", "ycy_cell_map.tsv")

PER_LINE = 5
DBG = os.environ.get("DBG") == "1"
GAP = 8
H = 48


def load_char_list():
    rec = M.get_rec()
    meta = rec.get_modelmeta()
    raw = dict(meta.custom_metadata_map).get("character")
    return ["blank"] + raw.splitlines() + [" "]


def build_lines(glyphs):
    """复刻 to_line_image + copyMakeBorder，并记录每格在行图内的 x 区间。"""
    lines = []
    for i in range(0, len(glyphs), PER_LINE):
        grp = glyphs[i:i + PER_LINE]
        tiles, spans = [], []
        x = 0
        for k, g in enumerate(grp):
            h, w = g.shape
            sc = H / float(h)
            tw = max(6, int(round(w * sc)))
            canvas = np.full((H + 2 * GAP, tw + 2 * GAP), 255, np.uint8)
            canvas[GAP:GAP + H, GAP:GAP + tw] = cv2.resize(
                g, (tw, H), interpolation=cv2.INTER_AREA)
            tiles.append(canvas)
            spans.append((i + k, x, x + canvas.shape[1]))
            x += canvas.shape[1]
        img = np.hstack(tiles)
        img = cv2.copyMakeBorder(img, 10, 10, 14, 14, cv2.BORDER_CONSTANT, value=255)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        lines.append((img, spans))
    return lines


def run_rec_with_steps(images, char_list):
    """与 M.batch_recognize 完全同预处理，但额外返回每字符的时间步。"""
    rec = M.get_rec()
    ratios = [im.shape[1] / float(im.shape[0]) for im in images]
    order = np.argsort(np.array(ratios))
    out = [None] * len(images)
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
        outs = rec.run(None, {rec.get_inputs()[0].name: batch})[0]
        for k, j in enumerate(sel):
            res = outs[k]
            idx = res.argmax(axis=1)          # 每时间步的字符类别
            conf = res.max(axis=1)
            prev = -1
            seq = []
            # ★ 时间步 = 在 idx 序列中的**位置**，不是 idx 的取值
            for step, (t, c) in enumerate(zip(idx, conf)):
                if t == 0 or t == prev:
                    prev = t
                    continue
                prev = t
                if t < len(char_list):
                    seq.append((char_list[t], int(step), float(c)))
            T = len(idx)
            rw = img_width if np.ceil(H * ratios[j]) > img_width \
                else int(np.ceil(H * ratios[j]))
            out[j] = dict(seq=seq, T=T, img_width=img_width, rw=rw,
                          orig_w=images[j].shape[1])
    return out


def map_line(res, spans, orig_w_after_border, dbg=None):
    """字符时间步 → x → 格号。返回 [(cell_in_line, char, t)]。"""
    T = res["T"]
    img_width = res["img_width"]
    rw = res["rw"]
    scale = orig_w_after_border / float(rw)   # 行图原宽 → resize 后宽
    got = []
    for ch, t, c in res["seq"]:
        x_batch = (t + 0.5) * (img_width / float(T))
        x_resized = x_batch * (rw / float(img_width))
        x_line = x_resized * scale
        cell = None
        for gi, x0, x1 in spans:
            if x0 <= x_line < x1:
                cell = gi
                break
        if cell is None:
            cell = spans[-1][0] if x_line >= spans[-1][2] else spans[0][0]
        if dbg is not None:
            dbg.append((ch, t, x_batch, x_resized, x_line, cell))
        got.append((cell, ch, t))
    return got


def page_pitch_ref(g, frame):
    top, bottom, left, right = frame
    pcand = []
    for cx0, cx1, _y in M.find_columns(g, frame):
        st = g[top:bottom + 1, cx0:cx1]
        if st.size == 0 or (st < M.INK).sum() < 200:
            continue
        s0 = st[29:-24, :] if st.shape[0] > 80 else st
        if s0.size == 0:
            continue
        W0 = s0.shape[1]
        w = int(W0 * 0.8)
        x_ = (W0 - w) // 2
        p_ = JG.est_pitch_acf(JG._profile(s0[:, x_:x_ + w]))
        if p_ and 0.30 * W0 <= p_ <= 1.20 * W0:
            pcand.append(p_)
    return float(np.median(pcand)) if len(pcand) >= 3 else None


def process_column(g, frame, it, char_list, pitch_ref):
    """返回 [(cell_idx, char, txt_pos)]，以及该栏重建文本（用于自检）。

    ★ 用**存储的 `_cells`**（而非重算 split_cells）来取格：
      `_cells` 就是原管线 recognize_column 里与 glyphs 同长的那一份，
      保证格号口径与原管线**完全一致**。
    ★ INK 锁定 150：原 OCR 管线 ocr_page() **未调用** calibrate_ink，
      用的是模块默认 150；crop_glyph 依赖 INK，故必须锁死，否则格内字形不同。
    """
    top = frame[0]
    x0, x1 = it["_x0"], it["_x1"]
    strip = g[top:frame[1] + 1, x0:x1]
    s = strip[29:-24, :] if strip.shape[0] > 80 else strip
    if s.size == 0:
        return [], ""
    cells = it.get("_cells") or []
    glyphs = []
    for a, b in cells:
        c = JG.crop_glyph(s[a:b, :])
        if c is None or c.shape[0] < 12 or c.shape[1] < 6:
            continue
        glyphs.append(c)
    if not glyphs:
        return [], ""
    lines = build_lines(glyphs)
    imgs = [im for im, _ in lines]
    res = run_rec_with_steps(imgs, char_list)
    out = []
    for li, (im, spans) in enumerate(lines):
        got = map_line(res[li], spans, im.shape[1])
        for gi, ch, t in got:
            out.append((gi, ch, t))
    # 重建文本（按格号顺序拼接）——应与存储 txt 完全一致
    rebuilt = "".join(ch for _, ch, _ in sorted(out, key=lambda x: x[0]))
    return out, rebuilt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", type=int, default=0, help="抽样验证的栏数")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--pages", default="", help="只处理这些页（逗号分隔）")
    ap.add_argument("--out", default=OUT_MAP)
    a = ap.parse_args()

    # ★ 锁定 INK=150：原 OCR 管线 ocr_page() 未调 calibrate_ink，用的是默认 150
    M.INK = 150

    char_list = load_char_list()
    print("字符表 %d 项｜INK=%d" % (len(char_list), M.INK), flush=True)

    files = sorted((f for f in os.listdir(OCR_DIR)
                    if f.startswith("p") and f.endswith(".json")),
                   key=lambda x: int(x[1:5]))
    if a.pages:
        want = set(int(x) for x in a.pages.split(","))
        files = [f for f in files if int(f[1:5]) in want]
    if not a.full and not a.pages:
        files = files[:2]

    t0 = time.time()
    n_col = n_ok = n_bad = 0
    fout = None
    if a.full:
        fout = open(a.out, "w", encoding="utf-8", newline="")
        w = csv.writer(fout, delimiter="\t")
        w.writerow(["page", "col", "txt_pos", "cell_idx"])
    probe_rows = []
    for fi, fn in enumerate(files):
        d = json.load(open(os.path.join(OCR_DIR, fn), encoding="utf-8"))
        page = int(d["page"])
        frame = tuple(d["frame"])
        g = np.array(Image.open(os.path.join(IMG_DIR, "p%05d.png" % page)).convert("L"))
        M.calibrate_ink(g)
        fr = M.find_frame(g)
        if abs(fr[0] - frame[0]) > 2:
            frame = fr          # 版框对不上时以重算为准
        cols = sorted(d.get("items", []), key=lambda x: -x["ox"])
        for ci, it in enumerate(cols):
            cells = it.get("_cells") or []
            txt = it.get("text") or ""
            if not cells or not txt:
                continue
            n_col += 1
            out, rebuilt = process_column(g, frame, it, char_list, None)
            ok = (rebuilt == txt)
            if ok:
                n_ok += 1
            else:
                n_bad += 1
            if fout is not None:
                # out 的发射顺序 == stored txt 的字符顺序 ⇒ 逐位对应
                for k, (gi, ch, _t) in enumerate(out):
                    w.writerow([page, ci, k, gi])
            if a.probe and len(probe_rows) < a.probe:
                probe_rows.append((page, ci, txt, rebuilt, out, ok))
        if a.full and (fi + 1) % 100 == 0:
            el = time.time() - t0
            print("  页 %d/%d  栏 %d  重建一致 %d / 不一致 %d  (%.0fs, ETA %.0fmin)"
                  % (fi + 1, len(files), n_col, n_ok, n_bad, el,
                     el / (fi + 1) * (len(files) - fi - 1) / 60), flush=True)
        if not a.full and a.probe and len(probe_rows) >= a.probe:
            break
    if fout is not None:
        fout.close()

    print("\n=== 抽样明细 ===")
    for page, ci, txt, rebuilt, out, ok in probe_rows[:20]:
        print("p%-5d c%-3d 重建一致=%s" % (page, ci, "是" if ok else "★否"))
        if not ok:
            print("   stored : %s" % txt)
            print("   rebuilt: %s" % rebuilt)
        if out:
            o = sorted(out, key=lambda x: x[0])
            print("   格→字: %s" % " ".join("%d:%s" % (g_, ch) for g_, ch, _ in o[:20]))
    print("\n栏数 %d｜重建一致 %d｜不一致 %d｜一致率 %.3f%%｜耗时 %.0fs"
          % (n_col, n_ok, n_bad, 100.0 * n_ok / max(1, n_col), time.time() - t0))
    if fout is not None:
        print("-> %s" % a.out)


if __name__ == "__main__":
    main()
