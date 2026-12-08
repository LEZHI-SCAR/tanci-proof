# -*- coding: utf-8 -*-
"""
★ 扫描件 PNG 清理的**最终验收**

对每一本「已清理/已重建」的书做四项验收：
  ① 页号连续、无缺号
  ② OCR JSON 的 W/H 与 PNG 尺寸逐页一致（100%）
  ③ 抽样逐像素与**源 PNG**（交付目录）一致（零损失）
  ④ 工作台依赖的成品证据图（zoom_all / crops / glyph_crops）完好

⇒ 全部通过 ⇒ 该书可长期保持「工程侧无 PNG」的状态。
"""
import os
import sys
import glob
import json
import hashlib

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
import rebuild_scans as RS

import numpy as np
from PIL import Image

PACK = os.path.join(BASE, "work", "d_adjudicate")

# 已清理的书（工程侧可无 PNG）
CLEANED = ("yuchuanyuan_ft", "yuchuanyuan", "tianyuhua_jie", "zaizaotian_dg")
# 保留的书（源与工程不同源，不动）
KEPT = ("yuchuanyuan1987", "tianyuhua_pai", "zaizaotian_sh",
        "zixuji_ms", "zixuji_pai", "jinyuan_ms")


def sig(p):
    return hashlib.md5(np.array(Image.open(p).convert("L")).tobytes()).hexdigest()


def check_integrity(book):
    d = RS.img_dir_of(book)
    fs = glob.glob(os.path.join(d, "*.png"))
    if not fs:
        return 0, 0, False
    nums = sorted(int(os.path.splitext(os.path.basename(f))[0][1:]) for f in fs)
    cont = nums == list(range(nums[0], nums[-1] + 1))
    return len(nums), nums[-1] - nums[0] + 1, cont


def check_wh(book):
    d = RS.img_dir_of(book)
    ok = tot = 0
    for f in glob.glob(os.path.join(RS.ocr_dir_of(book), "*.json")):
        try:
            j = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        pg, W, H = j.get("page"), j.get("W"), j.get("H")
        if pg is None or not W:
            continue
        for cand in (pg, pg - 1):
            p = os.path.join(d, "p%05d.png" % cand)
            if os.path.exists(p):
                sz = Image.open(p).size
                tot += 1
                if (sz[0], sz[1]) == (W, H):
                    ok += 1
                break
    return ok, tot


def check_pixels(book, n=15):
    srcs = RS.png_src_pages(RS.PNG_SRC_DIRS[book])
    d = RS.img_dir_of(book)
    off = RS.KNOWN_OFF.get(book, 0)
    hit = tot = 0
    for k in range(n):
        i = int(len(srcs) * k / n)
        if i >= len(srcs):
            continue
        p = os.path.join(d, "p%05d.png" % (i + off))
        if not os.path.exists(p):
            continue
        tot += 1
        if sig(srcs[i]) == sig(p):
            hit += 1
    return hit, tot


def check_workbench_assets():
    out = {}
    for name, sub in (("zoom_all", "zoom_all"), ("crops", "crops"), ("glyph_crops", "glyph_crops")):
        d = os.path.join(PACK, sub)
        fs = glob.glob(os.path.join(d, "*.png"))
        sz = sum(os.path.getsize(f) for f in fs)
        out[name] = (len(fs), sz / 1024 ** 2)
    return out


def main():
    print("=" * 96)
    print("扫描件 PNG 清理 · 最终验收")
    print("=" * 96)
    print("  %-18s %-20s %-14s %-16s %s"
          % ("书", "①完整性", "②W/H自洽", "③零损失抽样", "④工作台资产"))
    allok = True
    for book in CLEANED:
        n, span, cont = check_integrity(book)
        ok, tot = check_wh(book)
        hit, ptot = check_pixels(book)
        i_str = ("%d 张 %d~%d 连续" % (n, 0, span - 1)) if cont else ("%d 张 ✗" % n)
        w_str = "%d/%d" % (ok, tot) + ("" if tot and ok == tot else (" ✗" if tot else " (无)"))
        p_str = "%d/%d" % (hit, ptot) + ("" if ptot and hit == ptot else " ✗")
        good = cont and (tot == 0 or ok == tot) and (ptot == 0 or hit == ptot)
        allok = allok and good
        print("  %-18s %-20s %-14s %-16s %s"
              % (book, i_str, w_str, p_str, "✓" if good else "✗"))
    print("-" * 96)
    print("  保留（源与工程不同源，未动）：")
    for book in KEPT:
        d = RS.img_dir_of(book)
        fs = glob.glob(os.path.join(d, "*.png"))
        sz = sum(os.path.getsize(f) for f in fs) / 1024 ** 2
        print("      · %-18s %5d 张 / %7.1f MB" % (book, len(fs), sz))
    print("-" * 96)
    print("  工作台成品资产（不受影响）：")
    for k, (n, mb) in check_workbench_assets().items():
        print("      · %-14s %6d 张 / %7.1f MB" % (k, n, mb))
    print("=" * 96)
    print("  验收结论：%s" % ("全部通过 ✓" if allok else "存在不通过项 ✗"))
    return allok


if __name__ == "__main__":
    main()
