# -*- coding: utf-8 -*-
"""核对存疑回次（15/28/30/31/32）的页位与栏结构。

目的：在把 patch 接入流水线之前，确认每一回的「回号栏」真的落在正确页，
而不是把版心回号误当标题。
"""
import os, sys, json, re

BASE = os.path.dirname(os.path.abspath(__file__))
OCR = os.path.join(BASE, "ocr_cht")
WORK = os.path.join(BASE, "work")


def cols(page):
    f = os.path.join(OCR, "p%04d.json" % page)
    d = json.load(open(f, encoding="utf-8"))
    return [(it.get("text") or "").strip() for it in d["items"]]


def dump(page, lo=0, hi=None, tag=""):
    c = cols(page)
    hi = len(c) if hi is None else hi
    print("--- p%d (%d 栏) %s" % (page, len(c), tag))
    for i in range(lo, min(hi, len(c))):
        print("    col%-3d %r" % (i, c[i]))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"

    if which in ("all", "15"):
        print("=" * 70, "\n[回15] 候选页 560 / 563")
        for p in (560, 561, 562, 563, 564):
            dump(p, 0, 6)
        print("... p563 尾部")
        dump(563, 100, None)

    if which in ("all", "28"):
        print("=" * 70, "\n[回28] 候选页 1077 / 1078")
        for p in (1076, 1077, 1078):
            dump(p, 0, 6)
        print("... p1077 尾部")
        dump(1077, 96, None)
        print("... p1078 尾部")
        dump(1078, 96, None)

    if which in ("all", "30"):
        print("=" * 70, "\n[回30] 候选页 1173 / 1174 / 1176")
        for p in (1173, 1174, 1175):
            dump(p, 0, 6)
        print("... p1173 尾部")
        dump(1173, 110, None)

    if which in ("all", "31"):
        print("=" * 70, "\n[回31] 候选页 1219 / 1220 / 1222")
        for p in (1219, 1220, 1221):
            dump(p, 0, 6)

    if which in ("all", "32"):
        print("=" * 70, "\n[回32] 候选页 1267")
        dump(1267, 0, 6)
        dump(1267, 16, 30)
