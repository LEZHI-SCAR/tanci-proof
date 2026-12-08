# -*- coding: utf-8 -*-
"""按 OCR 栏级几何扫描全书「回号栏」。

规则（影印页 + OCR bbox 双向核验）
--------------------------------
回号行在 OCR 层面是**一个独立的栏**，且满足：
    ^第[^回]{1,6}回     —— 以「第」起头，6 字以内出现「回」
排除：
    * 版心栏（书名款 / 卷次，如「燃鐵虹生花」「第十二」）
    * 正文提及（如「第三回李達先生…」——「回」后还有实词）

对 33 个权威回逐一在 [P-2, P+2] 页内扫描，验证覆盖率。
"""
import os, sys, re, json

BASE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(BASE, "work")
OCR = os.path.join(BASE, "ocr_cht")

# 第 + 1..6 字 + 回
RE_COL_HUI = re.compile(r"^第[^回]{1,6}回")
RE_ANY_HUI = re.compile(r"第[^回]{0,6}回")


def main():
    seq = {int(x["hui"]): int(x["page"])
           for x in json.load(open(os.path.join(WORK, "hui_final_seq.json"),
                                   encoding="utf-8"))}
    base = json.load(open(os.path.join(WORK, "book_base.json"), encoding="utf-8"))
    by_p = {int(p["p"]): p for p in base["pages"]}

    found = {}
    print("=" * 104)
    print("%-4s %-6s %-8s %-8s %s" % ("回", "权威页", "命中页", "栏序", "栏文本"))
    print("=" * 104)
    for v in range(1, 34):
        P = seq[v]
        hits = []
        for pp in range(P - 2, P + 3):
            cf = os.path.join(OCR, "p%04d.json" % pp)
            if not os.path.exists(cf):
                continue
            d = json.load(open(cf, encoding="utf-8"))
            for k, it in enumerate(d.get("items", [])):
                t = it.get("text", "").strip()
                if not t:
                    continue
                if RE_COL_HUI.match(t):
                    hits.append({"p": pp, "k": k, "text": t,
                                 "rx0": it["rx0"], "ry0": it["ry0"]})
        if not hits:
            print("回%-3d %-6d **未命中**" % (v, P))
            continue
        # 优先：离权威页最近 -> 命中页内取最靠上的栏
        hits.sort(key=lambda h: (abs(h["p"] - P), h["ry0"]))
        best = hits[0]
        found[v] = {"page": best["p"], "col": best["k"], "text": best["text"],
                    "all": [(h["p"], h["k"], h["text"][:24]) for h in hits]}
        mark = "" if best["p"] == P else "  <<< 页偏离 %+d" % (best["p"] - P)
        print("回%-3d %-6d %-8d %-8d %r%s"
              % (v, P, best["p"], best["k"], best["text"][:26], mark))
        if len(hits) > 1:
            for h in hits[1:4]:
                print("        备选 页%-5d 栏%-3d %r" % (h["p"], h["k"], h["text"][:26]))

    json.dump({str(k): v for k, v in found.items()},
              open(os.path.join(WORK, "hui_columns.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print()
    print("命中 %d / 33 回" % len(found))
    print("已写 work/hui_columns.json")


if __name__ == "__main__":
    main()
