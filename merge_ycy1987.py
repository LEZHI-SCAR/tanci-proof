# -*- coding: utf-8 -*-
"""合并《玉钏缘》1987 版导出的多个 PDF（分批打印产物），按页码重排。

用法（主环境）：
    "D:/Python/Python314/python.exe" merge_ycy1987.py
把 D:////文稿夹////新书////玉钏缘 1987版\\ 下所有 *.pdf 合并为
books/yuchuanyuan1987/src/玉钏缘1987-合并.pdf，并打印每份文件的页数清单
供人工核对册序（合并顺序 = 文件名排序，可在 FILES 里手工调整）。
"""
import os, sys, glob
import fitz

SRC = r"D://文稿夹//新书//玉钏缘 1987版"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "books", "yuchuanyuan1987", "src", "玉钏缘1987-合并.pdf")

def main():
    files = sorted(glob.glob(os.path.join(SRC, "*.pdf")))
    if not files:
        print("无 PDF"); return 1
    total = 0
    print("=== 参与合并的文件（按此顺序）===")
    docs = []
    for f in files:
        d = fitz.open(f)
        print("  %4d 页  %s" % (d.page_count, os.path.basename(f)))
        docs.append(d); total += d.page_count
    print("合计 %d 页" % total)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out = fitz.open()
    for d in docs:
        out.insert_pdf(d)
    out.save(OUT, garbage=3, deflate=True)
    print("-> %s" % OUT)
    return 0

if __name__ == "__main__":
    sys.exit(main())
