# -*- coding: utf-8 -*-
"""把影印本 PDF 的指定页渲染成 PNG（用于人工/视觉核验版式）。

用法
----
    python render_page.py 402 370 407
    python render_page.py 402 --scale 150
"""
import os
import sys

import pypdfium2 as pdfium

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PDF = r"D:\文稿夹\新书\繡像筆生花-邱心如\繡像筆生花-邱心如.pdf"
OUT = os.path.join(BASE, "work")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    scale = 130.0
    for a in sys.argv[1:]:
        if a.startswith("--scale="):
            scale = float(a.split("=")[1])
    if not args:
        print(__doc__)
        return
    pdf = pdfium.PdfDocument(PDF)
    for p in [int(a) for a in args]:
        page = pdf[p - 1]
        img = page.render(scale=scale).to_pil()
        dst = os.path.join(OUT, "view_p%d.png" % p)
        img.save(dst)
        print("p%d -> %s  (%dx%d)" % (p, dst, img.width, img.height))


if __name__ == "__main__":
    main()
