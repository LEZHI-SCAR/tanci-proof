# -*- coding: utf-8 -*-
"""《再造天》石印绘图本 —— OCR 文本拼装（E-68 收尾件）。

输入：`books/zaizaotian_sh/ocr2/pNNNN.json`（`ocr_zaizaotian_sh.py` 产物，
      items 已按「右半页先读、栏右→左」排好 `ord`）。
输出：
  - `work/zt_sh_text.txt`     连续文本流（页标记 + 栏文本，制表可再加工）
  - `work/zt_sh_text_plain.txt` 纯正文（去页标记，供 4-gram 对齐/互校）
  - `work/zt_sh_stats.json`   分层质检统计

用法（主环境）：
    "D:/Python/Python314/python.exe" assemble_zaizaotian_sh.py
"""
import glob
import json
import os
import re
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
HAN = re.compile(r"[\u4e00-\u9fff]")
JUNK = re.compile(r"[^\u4e00-\u9fff，。？！；：、·]+")
PUNCT_OK = "，。？！；：、·"


def main():
    ocr_dir = os.path.join(BASE, "books", "zaizaotian_sh", "ocr2")
    fs = sorted(glob.glob(os.path.join(ocr_dir, "p*.json")))
    if not fs:
        print("no ocr2 output; run ocr_zaizaotian_sh.py first")
        return 1

    pages = []
    for f in fs:
        d = json.load(open(f, encoding="utf-8"))
        pno = int(re.search(r"p(\d+)", f).group(1))
        items = d.get("items", [])
        # 双保险：按 ord 排（do_page 已排过）
        items = sorted(items, key=lambda x: x.get("ord", 0))
        cols = []
        for it in items:
            t = (it.get("text") or "").strip()
            if not t:
                continue
            nh = len(HAN.findall(t))
            nch = it.get("chars", 0) or len(t)
            if nch < 8 or (nch and nh / max(1, nch) < 0.55):
                continue  # 版心/框线残片（与 OCR 端同判据，防漏网）
            cols.append({"text": t, "score": it.get("score", 0.0),
                         "chars": nch, "han": nh})
        pages.append({"p": pno, "ink": d.get("ink"), "cols": cols})

    # ---- 产出 1：带页标记的文本流 ----
    L = ["【繪圖再造天（續再生緣）· NLC 錦章書局石印本 · 欄級 OCR 初稿】",
         "【說明】文字來源：石印繪圖本 224 頁欄級 OCR（E-68 管線）；",
         "　　本稿為**自身可讀化初稿**，與道光本《再造天-機械校對版》互校用，",
         "　　非對校本、無校記；石印小字辨識誤差高於刻本，引用須回核圖。",
         ""]
    plain = []
    for pg in pages:
        txts = [c["text"] for c in pg["cols"]]
        body = "".join(txts)
        L.append("========== 第 %04d 頁 ==========" % pg["p"])
        # 每栏一行，保持栏界信息（供后续按栏对齐）
        for t in txts:
            L.append(t)
        plain.append(body)
    out1 = os.path.join(BASE, "work", "zt_sh_text.txt")
    open(out1, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")

    # ---- 产出 2：纯正文 ----
    out2 = os.path.join(BASE, "work", "zt_sh_text_plain.txt")
    open(out2, "w", encoding="utf-8", newline="\n").write("\n".join(plain) + "\n")

    # ---- 分层统计（纪律第 5 条：插图/序/正文分域）----
    tot_han = tot_score = 0
    domains = {"空页/插图页(<40字)": [], "低产页(40~200)": [],
               "正文页(>=200)": []}
    for pg in pages:
        h = sum(c["han"] for c in pg["cols"])
        s = [c["score"] for c in pg["cols"] if c["score"] > 0]
        m = sum(s) / len(s) if s else 0.0
        tot_han += h
        tot_score += m * len(s)
        key = ("空页/插图页(<40字)" if h < 40 else
               "低产页(40~200)" if h < 200 else "正文页(>=200)")
        domains[key].append((pg["p"], h, round(m, 3)))
    stats = {
        "pages": len(pages),
        "total_han": tot_han,
        "domains": {k: {"n": len(v),
                        "pages": v[:12],
                        "han": sum(x[1] for x in v)}
                    for k, v in domains.items()},
    }
    out3 = os.path.join(BASE, "work", "zt_sh_stats.json")
    json.dump(stats, open(out3, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("页数 %d  总汉字 %d" % (len(pages), tot_han))
    for k, v in stats["domains"].items():
        print("  %-18s %3d 页  %6d 字" % (k, v["n"], v["han"]))
    print("-> %s\n-> %s\n-> %s" % (out1, out2, out3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
