# -*- coding: utf-8 -*-
"""D-④ 下游：用修正后的格位映射重建 refs（rec_pos → page/col/cell）。

★ 背景
  `build_ft_dataset.rebuild_stream_ft()` 用 `gi = m.start()`（txt 内字符下标）
  直接当格号，而 txt 与 `_cells` 因识别器漏字而**不等长**（74.7% 的栏），
  ⇒ 格号整体错位（实测 dc=站 的图是「馬」、dc=傅 的图是「植」）。
  `fix_cell_map.py` 用 CTC 时间轴重建了 **字符序 ↔ 格序** 的真映射，
  本脚本据此重建 refs。

产出：
  work/ycy_refs_fixed.npz   page[], col[], cell[]（下标 = rec_pos）
  work/ycy_refs_fixed.tsv   rec_pos, page, col, cell, char（可读）

用法：python rebuild_refs.py
"""
import csv
import glob
import json
import os
import sys

import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
import build_ft_dataset as BFD  # noqa: E402

OCR_DIR = os.path.join(BASE, "books", "yuchuanyuan_ft", "ocr")
MAP_TSV = os.path.join(BASE, "work", "ycy_cell_map.tsv")
OUT_NPZ = os.path.join(BASE, "work", "ycy_refs_fixed.npz")
OUT_TSV = os.path.join(BASE, "work", "ycy_refs_fixed.tsv")


def load_map():
    m = {}
    with open(MAP_TSV, encoding="utf-8") as f:
        r = csv.reader(f, delimiter="\t")
        next(r)
        for page, col, tp, cell in r:
            key = (int(page), int(col))
            lst = m.get(key)
            if lst is None:
                lst = m[key] = []
            tp = int(tp)
            while len(lst) <= tp:
                lst.append(-1)
            lst[tp] = int(cell)
    return m


def main():
    print("[1/3] 读格位映射 ...", flush=True)
    m = load_map()
    print("      %d 栏" % len(m), flush=True)

    print("[2/3] 重建流 ...", flush=True)
    chars, refs = [], []
    n_fallback = 0
    n_col = 0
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
            n_col += 1
            cm = m.get((page, ci))
            for mm in BFD.HAN.finditer(txt):
                gi = mm.start()
                if gi >= len(cells):
                    break
                ch = mm.group(0)
                cell = cm[gi] if (cm is not None and gi < len(cm) and cm[gi] >= 0) \
                    else -1
                if cell < 0:
                    cell = gi          # 兜底：无映射时退回旧口径
                    n_fallback += 1
                chars.append(ch)
                refs.append((page, ci, cell))
    rec = "".join(chars)
    print("      栏 %d｜流 %d 字｜兜底 %d（%.3f%%）"
          % (n_col, len(rec), n_fallback, 100.0 * n_fallback / max(1, len(rec))),
          flush=True)

    # ---- 一致性自检：新旧两套 refs 的文字必须完全相同 ----
    rec_old, refs_old, _, _ = BFD.rebuild_stream_ft()
    print("[3/3] 自检 ...", flush=True)
    print("      文本与旧流一致：%s" % ("是" if rec == rec_old else "★否"))
    if rec != rec_old:
        n = min(len(rec), len(rec_old))
        diff = sum(1 for i in range(n) if rec[i] != rec_old[i])
        print("      长度 %d vs %d，前段差异 %d 处" % (len(rec), len(rec_old), diff))

    arr = np.array(refs, dtype=np.int32)
    np.savez_compressed(OUT_NPZ, page=arr[:, 0], col=arr[:, 1], cell=arr[:, 2])

    # 单调性检查：同一栏内，字符序增加时格号应不减
    bad_mono = 0
    prev_key = None
    prev_cell = -1
    for (page, ci, cell) in refs:
        key = (page, ci)
        if key != prev_key:
            prev_key, prev_cell = key, -1
        if cell < prev_cell:
            bad_mono += 1
        prev_cell = cell
    print("      栏内格号单调性违例 %d（%.4f%%）"
          % (bad_mono, 100.0 * bad_mono / max(1, len(refs))))

    with open(OUT_TSV, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["rec_pos", "page", "col", "cell", "char"])
        for i, ((page, ci, cell), ch) in enumerate(zip(refs, chars)):
            w.writerow([i, page, ci, cell, ch])
    print("-> %s" % OUT_NPZ)
    print("-> %s" % OUT_TSV)
    return 0


if __name__ == "__main__":
    sys.exit(main())
