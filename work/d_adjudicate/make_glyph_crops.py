"""
D-⑮：歧义字批次的证据图生成（复用**已验证正确**的 ycrop.column_strip）

★ 为什么不用「单字裁图」：
  `_cells` 的格带与真实字形**错位约半格** ⇒ 裁单字会裁出**别的字**（实测 8/8 全错）。
  `zoom_all` 用的是**连续栏图 + 红框**（span=2 格高），D-⑪ 目视验证过位置准确
  （#1 框住「驗」、#6「粗」、#9「問」）⇒ **直接复用同一路径**。

产出：glyph_crops/z_<rec_pos>.png（按 rec_pos 命名，对齐待核表的坐标）
"""
import os, sys, csv, time
import numpy as np

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PACK = os.path.join(BASE, "work", "d_adjudicate")
sys.path.insert(0, BASE)
sys.path.insert(0, PACK)

import ycrop

OUT = os.path.join(PACK, "glyph_crops")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--span", type=float, default=2.0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    todo = list(csv.DictReader(
        open(os.path.join(BASE, "work", "ycy_glyph_todo.tsv"), encoding="utf-8"), delimiter="\t"))
    if a.limit:
        todo = todo[:a.limit]
    print("待核表 %d 条" % len(todo))

    z = np.load(os.path.join(BASE, "work", "ycy_refs_fixed.npz"))
    fpage, fcol, fcell = z["page"], z["col"], z["cell"]
    # ★ 加大页图缓存（页图 118MB/页 ⇒ 读盘是瓶颈）
    src = ycrop.Source(maxsize=24)

    # ★ 按页排序处理 ⇒ 同一页连续命中缓存
    order = sorted(range(len(todo)),
                   key=lambda i: (int(fpage[int(todo[i]["刻第N字"])])
                                  if int(todo[i]["刻第N字"]) < len(fpage) else 10**9))
    ok = fail = 0
    t0 = time.time()
    done = 0
    for oi in order:
        r = todo[oi]
        i = done
        done += 1
        N = int(r["刻第N字"])
        if N >= len(fpage):
            fail += 1
            continue
        page, col, cell = int(fpage[N]), int(fcol[N]), int(fcell[N])
        try:
            img, box = ycrop.column_strip(src, page, col, cell, span=a.span)
            if img is None:
                fail += 1
                continue
            p = os.path.join(OUT, "z_%05d.png" % N)
            img.save(p)
            ok += 1
        except Exception:
            fail += 1
        if done % 500 == 0:
            print("  %d/%d  成功 %d 失败 %d  %.0fs" % (done, len(todo), ok, fail, time.time() - t0),
                  flush=True)
    print("完成：成功 %d，失败 %d，耗时 %.0fs" % (ok, fail, time.time() - t0))
    print("输出：%s" % OUT)


if __name__ == "__main__":
    main()
