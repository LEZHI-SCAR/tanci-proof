# -*- coding: utf-8 -*-
"""D-⑧：为**全量 22,012 条**生成 zoom 证据图（目标上下各 2 格 + 红框）。

★ 为什么不用现成的 cell：
  `_cells` 的格带与真实字形**错位约半格** ⇒ 按格带裁的单字格是**残字**，
  实测模型命中率仅 24.5%（对照：随机普通字 39.7%）。
  zoom（连续栏图 + 红框）实测 62.3%，且 token 更省 ⇒ 全量用 zoom。

输出：work/d_adjudicate/items_zoom.tsv（id → zoom 路径）
"""
import os, sys, csv, argparse
import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, os.path.join(BASE, "work", "d_adjudicate"))
import ycrop

PACK = os.path.join(BASE, "work", "d_adjudicate")
OUT_TSV = os.path.join(PACK, "items_zoom.tsv")
ZOOM_DIR = os.path.join(PACK, "zoom_all")
REFS = os.path.join(BASE, "work", "ycy_refs_fixed.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--span", type=float, default=2.0)
    a = ap.parse_args()
    os.makedirs(ZOOM_DIR, exist_ok=True)

    rows = list(csv.DictReader(open(os.path.join(PACK, "items.tsv"), encoding="utf-8"),
                                delimiter="\t"))
    print("条目 %d" % len(rows))
    z = np.load(REFS)
    fpage, fcol, fcell = z["page"], z["col"], z["cell"]
    src = ycrop.Source()

    out = []
    n_ok = 0
    for i, r in enumerate(rows):
        rp = int(r["rec_pos"])
        page, col, cell = int(fpage[rp]), int(fcol[rp]), int(fcell[rp])
        rel = None
        try:
            img, box = ycrop.column_strip(src, page, col, cell, span=a.span)
            if img is not None:
                p = os.path.join(ZOOM_DIR, "z_%05d.png" % int(r["id"]))
                img.save(p)
                rel = os.path.relpath(p, BASE).replace("\\", "/")
                n_ok += 1
        except Exception as e:
            pass
        out.append({"id": r["id"], "tier": r["tier"], "juan": r["juan"],
                    "dc": r["dc"], "nc": r["nc"], "ctx_k": r["ctx_k"], "ctx_z": r["ctx_z"],
                    "zoom": rel or ""})
        if (i + 1) % 2000 == 0:
            print("  %d/%d  成功 %d" % (i + 1, len(rows), n_ok), flush=True)

    with open(OUT_TSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()), delimiter="\t",
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    print("写出 %s：%d 条，成功 %d（%.2f%%）" % (OUT_TSV, len(out), n_ok,
                                          100 * n_ok / max(1, len(out))))


if __name__ == "__main__":
    main()
