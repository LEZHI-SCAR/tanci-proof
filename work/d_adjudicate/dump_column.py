# -*- coding: utf-8 -*-
"""按条目 id 导出**整栏图**（疑难件回看用）。

工作台的上下文图只覆盖目标上下各 5.5 格；若整栏才能看清（例如版心干扰、
夹注、跨页），用本脚本导出整栏。

用法：
  python dump_column.py --id 1234 --out work/d_adjudicate/crops/o_001234.png
  python dump_column.py --id 1234 --view     # 只打印路径
"""
import argparse
import csv
import os
import sys

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "work", "d_adjudicate"))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import ycrop  # noqa: E402

PACK = os.path.join(BASE, "work", "d_adjudicate")
REFS = os.path.join(BASE, "work", "ycy_refs_fixed.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", type=int, required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    items = {}
    with open(os.path.join(PACK, "items.tsv"), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            items[int(r["id"])] = r
    it = items.get(a.id)
    if it is None:
        print("★ 找不到 id=%d" % a.id)
        return 2

    z = np.load(REFS)
    rp = int(it["rec_pos"])
    page, col, cell = int(z["page"][rp]), int(z["col"][rp]), int(z["cell"][rp])
    src = ycrop.Source()
    img = ycrop.column_full(src, page, col, cell)
    if img is None:
        print("★ 裁图失败")
        return 2
    out = a.out or os.path.join(PACK, "crops", "o_%06d.png" % a.id)
    img.save(out)
    print("条目 #%d｜卷 %s｜rec_pos %s｜dc=%s nc=%s"
          % (a.id, it["juan"], it["rec_pos"], it["dc"], it["nc"]))
    print("-> %s  (%dx%d)" % (out, img.width, img.height))
    return 0


if __name__ == "__main__":
    sys.exit(main())
