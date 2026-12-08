# -*- coding: utf-8 -*-
"""为 pseudo_label.py 生成**扩展目标源**清单。

背景
----
第一批伪标签覆盖 15 部书（511 段）。实测「新书」里还有 **20+ 部竖排弹词**
未被纳入（《三生石彈詞》《大明英烈傳》《娛萱草彈詞》《夢影緣》《明月珠彈詞》…），
合计 25 MB 以上文本。

这些书是**弹词**（与目标书《筆生花》同体裁），且多为**竖排小字本 OCR**
—— 正是最终交付形态所需的目标域。

为什么必须先做「列重建」
------------------------
竖排小字本的 RapidOCR 输出**跨列交错**（行长 2–9 字），
直接送入模型会得到乱序文本的伪标签 —— 噪声污染训练集。
列重建后（按列长重新切分）字序恢复，伪标签才有意义。

本脚本：
  1. 扫描新书，识别所有「竖排小字本」目录（自动推断列长）
  2. 对每个目录做列重建，写出重建后的文本到 work/rebuild/<label>/
  3. 生成 pseudo_label 用的 TARGET_SOURCES 片段（追加到脚本）
"""
import os
import re
import sys
import glob
import json
import collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
NEWBOOK = r"D:\文稿夹\新书"

import col_rebuild as CR

# 已纳入第一批的目录（不重复）
ALREADY = {
    "再生緣全傳_CADAL_IA", "再生緣_NLC892_抄本", "鳳凰山", "鳳雙飛全傳",
    "來生福彈詞", "大紅袍_福壽全傳", "雙珠鳳_全傳", "玉夔龍_全傳",
    "落金扇", "錦上花_CADAL", "文武香球", "玉钏缘", "榴花梦-李桂玉",
    "天雨花-陶贞怀",
}

# 排除：非弹词/与刻本校对无关
SKIP = {
    "荣耀笔记-20261002-230532-txt-多文件", "书", "元",
    "榴花梦晋江版", "榴花梦（1998版全十册）", "繡像筆生花-邱心如",
}


def is_vertical_small(path):
    """判断是否为竖排小字本：行长远小于页内总行数，且行长集中。"""
    pages = CR.raw_pages(path)[:12]
    if not pages:
        return None
    lens = []
    for pno, ls in pages:
        for l in ls:
            lens.append(len(l))
    if not lens:
        return None
    short = sum(1 for L in lens if L <= 12)
    if short / len(lens) < 0.85:
        return None
    return CR.detect_colchars(path, probe_pages=12)[0]


def main():
    outdir = os.path.join(BASE, "work", "rebuild")
    os.makedirs(outdir, exist_ok=True)

    plan = []
    for d in sorted(glob.glob(os.path.join(NEWBOOK, "*"))):
        if not os.path.isdir(d):
            continue
        name = os.path.basename(d)
        if name in SKIP or name in ALREADY:
            continue
        fs = sorted(glob.glob(os.path.join(d, "*.txt")))
        if not fs:
            continue
        # 只看有 RapidOCR 页标记的（真 OCR 产物）
        ocr = [f for f in fs if "=" in open(f, encoding="utf-8",
                                           errors="ignore").read(3000)]
        if not ocr:
            continue
        cc = is_vertical_small(ocr[0])
        if not cc or cc > 10:
            continue
        nbytes = sum(os.path.getsize(f) for f in fs)
        plan.append({"dir": name, "nfiles": len(fs), "colchars": cc,
                     "bytes": nbytes, "ocr_files": len(ocr)})

    plan.sort(key=lambda x: -x["bytes"])
    print("=== 识别出的竖排小字本（可作扩展目标域）===")
    print("%-26s %5s %8s %10s" % ("目录", "文件", "列长", "字节"))
    for p in plan:
        print("%-26s %5d %8d %10.1f KB"
              % (p["dir"], p["nfiles"], p["colchars"], p["bytes"] / 1024))
    tot = sum(p["bytes"] for p in plan)
    print("\n合计 %d 部 / %d 文件 / %.1f MB" % (len(plan), sum(p["nfiles"] for p in plan),
                                                tot / 1024 / 1024))

    # ---- 列重建 ----
    print("\n=== 列重建 ===")
    total_chars = 0
    for p in plan:
        src = os.path.join(NEWBOOK, p["dir"])
        dst = os.path.join(outdir, p["dir"])
        os.makedirs(dst, exist_ok=True)
        n = 0
        for f in sorted(glob.glob(os.path.join(src, "*.txt"))):
            txt, st = CR.rebuild_file(f, p["colchars"])
            if not txt:
                continue
            base = os.path.splitext(os.path.basename(f))[0]
            safe = re.sub(r"[^\w]", "_", base)[:50]
            with open(os.path.join(dst, safe + ".txt"), "w", encoding="utf-8") as g:
                g.write(txt)
            n += len(txt)
        total_chars += n
        print("  %-26s 列长 %d  重建 %7d 字" % (p["dir"], p["colchars"], n))
    print("\n重建总计 %d 字" % total_chars)

    with open(os.path.join(BASE, "work", "expand_plan.json"), "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=1)
    print("-> work/expand_plan.json")

    # ---- 生成 pseudo_label 的 TARGET_SOURCES 追加片段 ----
    lines = []
    for p in plan:
        lines.append('    ("%s", "%s", None, r".*\\.txt$"),' % (p["dir"], p["dir"]))
    frag = os.path.join(BASE, "work", "expand_sources.txt")
    with open(frag, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("-> work/expand_sources.txt （追加到 pseudo_label.TARGET_SOURCES）")


if __name__ == "__main__":
    main()
