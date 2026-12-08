# -*- coding: utf-8 -*-
"""用 PyMuPDF 渲染影印本指定页为 PNG（pypdfium2 在部分页上会失败时的备选）。

用法
----
    python render_page_fitz.py 402 370 --scale=130
"""
import os
import sys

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
    # PyMuPDF 装在另一个 site-packages 目录里，直接挂到 sys.path 上用
    for extra in (r"C:\Users\27968\.workbuddy\binaries\python\envs\tmp_pdf",):
        if os.path.isdir(extra) and extra not in sys.path:
            sys.path.insert(0, extra)
    import fitz
    doc = fitz.open(PDF)
    for p in [int(a) for a in args]:
        page = doc[p - 1]
        mat = fitz.Matrix(scale / 72.0, scale / 72.0)
        pix = page.get_pixmap(matrix=mat)
        dst = os.path.join(OUT, "view_p%d.png" % p)
        pix.save(dst)
        print("p%d -> %s  (%dx%d)" % (p, dst, pix.width, pix.height))


if __name__ == "__main__":
    main()
