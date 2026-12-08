# -*- coding: utf-8 -*-
"""重建《筆生花》完整回序 —— 栏级证据 + 首联结构 + 单调化。

判别「回首栏」的几何/结构特征（由 24 个已确认回归纳）
------------------------------------------------------
* 栏文本以「第…回」开头
* **「回」之后 ≥ 14 字** —— 即回号 + 首联(7) + 次联(7)
* 不含书名款（生花/華生/筆/像/捲/卷）—— 版心排除
* 少数回（回15）回号单独成栏（len ≤ 8），由单调性补位

输出：work/hui_seq_rebuild.json  —— 回 v -> {page, col, raw, tail}
"""
import os, re, json, glob, collections

BASE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(BASE, "work")
OCR = os.path.join(BASE, "ocr_cht")

RE_SHU = re.compile(r"(生花|華生|筆生花|繡像|綉像|像筆|捲|卷|彙)")
RE_COL_HUI = re.compile(r"^第([^回]{1,6})回(.*)$", re.S)
# 权威页（用于校验重建结果，不用于定位）
AUTH = {int(x["hui"]): int(x["page"])
        for x in json.load(open(os.path.join(WORK, "hui_final_seq.json"),
                                encoding="utf-8"))}
TOC_PAGES = {10, 11}


def main():
    cands = []
    for cf in sorted(glob.glob(os.path.join(OCR, "p*.json"))):
        p = int(os.path.basename(cf)[1:5])
        try:
            d = json.load(open(cf, encoding="utf-8"))
        except Exception:
            continue
        for k, it in enumerate(d.get("items", [])):
            t = (it.get("text") or "").strip()
            if not t or len(t) > 50:
                continue
            m = RE_COL_HUI.match(t)
            if not m:
                continue
            if RE_SHU.search(t):
                continue
            head, tail = m.group(1), m.group(2)
            cands.append({"p": p, "k": k, "text": t, "head": head, "tail": tail,
                          "rx0": it.get("rx0"), "ry0": it.get("ry0")})

    body = [c for c in cands if c["p"] not in TOC_PAGES]
    toc = [c for c in cands if c["p"] in TOC_PAGES]
    # 首回栏：回号后 ≥ 14 字（首联+次联）
    strong = [c for c in body if len(c["tail"]) >= 14]
    weak = [c for c in body if len(c["tail"]) < 14]
    strong.sort(key=lambda c: (c["p"], c["k"]))
    weak.sort(key=lambda c: (c["p"], c["k"]))

    print("目录栏 %d 条；正文栏 %d 条（强 %d / 弱 %d）"
          % (len(toc), len(body), len(strong), len(weak)))
    print()
    print("== 强首回栏（回号+双联），按页序 ==")
    for i, c in enumerate(strong):
        print("%3d  页%-5d 栏%-3d  %-14s | 联: %s"
              % (i + 1, c["p"], c["k"], c["head"] + "回", c["tail"][:16]))
    print()
    print("== 弱栏（可能是版心或独立回号栏）==")
    for c in weak:
        print("   页%-5d 栏%-3d  %r" % (c["p"], c["k"], c["text"][:26]))

    json.dump({"strong": strong, "weak": weak, "toc": toc},
              open(os.path.join(WORK, "hui_seq_rebuild.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print()
    print("已写 work/hui_seq_rebuild.json")


if __name__ == "__main__":
    main()
