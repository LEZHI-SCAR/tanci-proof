# -*- coding: utf-8 -*-
"""探针：验证 `txt` 字符序 与 `_cells` 格序 是否一一对应。

★ 背景（2026-11-23 发现）：
  `ocr_tyh_jie_mp.recognize_column()` 里
      glyphs / cellinfo  ← 每个**格**一条
      txt = "".join(batch_recognize(imgs))  ← **按行**识别，识别器丢字就少字
  ⇒ 当识别器在一行 5 格中漏认 1 字，txt 就比 cellinfo 短 1，
    此后所有字符的**格号全部前移**（错位只增不减）。
  而 `build_ft_dataset.rebuild_stream_ft()` 用
      gi = m.start()（txt 内字符下标） → cells[gi]
  ⇒ 取到的格与字符**不是同一个字**。

  本探针用「每格单独送识别」重跑若干栏，还原**每格真实字符**，
  再与存储的 txt 比对，量化错位。

用法：python probe_cell_align.py --n 30
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

import cv2  # noqa: E402
import jie_grid as JG  # noqa: E402
import ocr_tyh_jie_mp as M  # noqa: E402

OCR = os.path.join(BASE, "books", "yuchuanyuan_ft", "ocr")
IMG = os.path.join(BASE, "books", "yuchuanyuan_ft", "img", "s100")


def recognize_per_cell(strip, pitch_ref=None):
    """每格单独送识别 → [(cell_index, recognized_text), ...]（保留空串）。"""
    cells = JG.split_cells(strip, pitch_ref=pitch_ref)
    glyphs, cellinfo = [], []
    for a, b in cells:
        c = JG.crop_glyph(strip[a:b, :])
        if c is None or c.shape[0] < 12 or c.shape[1] < 6:
            continue
        glyphs.append(c)
        cellinfo.append((int(a), int(b)))
    imgs = []
    for g in glyphs:
        im = M.to_line_image([g])
        if im is None:
            imgs.append(None)
            continue
        im = cv2.copyMakeBorder(im, 10, 10, 14, 14, cv2.BORDER_CONSTANT, value=255)
        imgs.append(cv2.cvtColor(im, cv2.COLOR_GRAY2BGR))
    out = []
    for i, im in enumerate(imgs):
        if im is None:
            out.append("")
            continue
        try:
            res = M.batch_recognize([im])
        except Exception:
            res = []
        out.append(res[0][0] if res else "")
    return cellinfo, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()

    import build_ft_dataset as BFD
    rec, refs, cells_map, npages = BFD.rebuild_stream_ft()
    rows = list(__import__("csv").DictReader(
        open(os.path.join(BASE, "work", "d_verdict_detail.tsv"), encoding="utf-8"),
        delimiter="\t"))
    pend = [r for r in rows if r["conf"] == "待人工"]

    # 取前 n 个**互不同栏**的待人工条目
    seen, picks = set(), []
    for r in pend:
        rp = int(r["rec_pos"])
        page, col, gi = refs[rp]
        key = (int(page), int(col))
        if key in seen:
            continue
        seen.add(key)
        picks.append((rp, int(page), int(col), int(gi), r["dc"]))
        if len(picks) >= a.n:
            break

    n_ok = n_bad = 0
    shifts = []
    for rp, page, col, gi, dc in picks:
        d = json.load(open(os.path.join(OCR, "p%04d.json" % page), encoding="utf-8"))
        top, bottom, left, right = d["frame"]
        cols = sorted(d.get("items", []), key=lambda x: -x["ox"])
        it = cols[col]
        x0, x1 = it["_x0"], it["_x1"]
        g = np.array(Image.open(os.path.join(IMG, "p%05d.png" % page)).convert("L"))
        strip = g[top:bottom + 1, x0:x1]
        s = strip[29:-24, :] if strip.shape[0] > 80 else strip

        # 与原管线同口径的 pitch_ref
        pcand = []
        for cx0, cx1, _y in M.find_columns(g, d["frame"]):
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
        pitch_ref = float(np.median(pcand)) if len(pcand) >= 3 else None

        cellinfo, percell = recognize_per_cell(s, pitch_ref)
        stored = it["text"]
        # 还原映射：percell 逐格文本 → 展开成 (cell_idx -> txt_pos)
        # 先看 percell 拼起来是否等于 stored
        joined = "".join(percell)
        same = (joined == stored)
        # 真值：把 percell 逐格与 stored 对齐 → 每格对应 stored 中哪一段
        pos = 0
        shift_of_gi = None
        for k, t in enumerate(percell):
            if pos < len(stored) and stored[pos:pos + len(t)] == t:
                if k == gi:
                    shift_of_gi = k - pos
                pos += len(t)
            else:
                if k == gi:
                    shift_of_gi = None
        cell_txt = percell[gi] if gi < len(percell) else "<越界>"
        target_txt = stored[gi] if gi < len(stored) else "<越界>"
        match = (cell_txt == target_txt)
        if match:
            n_ok += 1
        else:
            n_bad += 1
        if shift_of_gi is not None:
            shifts.append(shift_of_gi)
        print("p%-5d c%-3d gi=%-4d 目标字符=%s | 该格实读=%-6s | stored[%d]=%-4s | %s | percell拼接==stored:%s"
              % (page, col, gi, dc, repr(cell_txt), gi, repr(target_txt),
                 "一致" if match else "★错位", same), flush=True)

    print("\n=== 汇总 ===")
    print("抽样 %d 栏：目标格与目标字符**一致** %d 栏 / **错位** %d 栏"
          % (len(picks), n_ok, n_bad))
    if shifts:
        print("可对齐的错位量分布：", sorted(set(shifts)),
              "中位 %d" % sorted(shifts)[len(shifts) // 2])


if __name__ == "__main__":
    main()
