# -*- coding: utf-8 -*-
"""提取 docx 里的《繡像筆生花》人工精校版 与《玉钏缘》docx 文本。

背景
----
用户提供的：
  新书/繡像筆生花-邱心如/人工精校版-笔生花-第七回 ....docx
  新书/玉钏缘/27_新刻玉釧緣全傳_卷十四上.docx
其中《筆生花》同名 .txt 是**空文件**，docx 才是有货的那一份。

产出（纯 D 盘工作区）
--------------------
  work/docx/笔生花_精校本_第七回.txt
  work/docx/玉钏缘_卷十四上.txt
  work/docx/黄金标准_清单.json
"""
import os
import re
import json
import glob
import zipfile

import docx

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"
OUTDIR = os.path.join(BASE, "work", "docx")

# (源 docx, 输出名, 书名标签)
JOBS = [
    (r"D:\文稿夹\新书\繡像筆生花-邱心如\人工精校版-笔生花-第七回 薄幸郎草堂合卺 贞烈女旅馆投缳.docx",
     "笔生花_精校本_第七回.txt", "繡像筆生花"),
    (r"D:\文稿夹\新书\玉钏缘\27_新刻玉釧緣全傳_卷十四上.docx",
     "玉钏缘_卷十四上.txt", "玉钏缘"),
]


W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def extract_raw(path):
    """绕过 python-docx 的 OPC 关系解析，直接从 word/document.xml 抽文本。

    有些 docx 的 .rels 里存在指向 'NULL' 的坏关系，python-docx 会直接抛
    KeyError。Word 本身能打开，但标准 OPC 读取会失败——这里只按段落切
    w:p，把 w:t 拼起来，w:tab / w:br 转成空格与换行。
    """
    import xml.etree.ElementTree as ET
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        cand = [n for n in names
                if n in ("word/document.xml", "word/document2.xml")]
        if not cand:
            cand = [n for n in names
                    if n.startswith("word/") and n.endswith(".xml")
                    and "document" in n.lower()]
        if not cand:
            raise RuntimeError("docx 内无 document.xml: %s" % names[:20])
        xml = z.read(sorted(cand, key=len)[-1])
    root = ET.fromstring(xml)
    body = root.find(W + "body")
    paras = []
    for p in body.iter(W + "p"):
        buf = []
        for node in p.iter():
            tag = node.tag
            if tag == W + "t":
                buf.append(node.text or "")
            elif tag == W + "tab":
                buf.append("\t")
            elif tag == W + "br" or tag == W + "cr":
                buf.append("\n")
        paras.append("".join(buf))
    return "\n".join(paras)


def extract(path):
    """按段落顺序抽取文本；空段落保留换行节奏。"""
    try:
        d = docx.Document(path)
        lines = [p.text for p in d.paragraphs]
        return "\n".join(lines)
    except Exception as e:
        print("   (python-docx 失败: %s -> 直读 XML)" % type(e).__name__)
        return extract_raw(path)


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    manifest = []
    for src, name, book in JOBS:
        if not os.path.exists(src):
            # 兜底：按关键字搜索
            key = "人工精校版" if "筆生花" in name else "玉釧緣全傳"
            hits = glob.glob(os.path.join(NEWBOOK, "**", "*.docx"), recursive=True)
            hits = [h for h in hits if key in os.path.basename(h)]
            if not hits:
                print("SKIP (未找到): %s" % src)
                continue
            src = hits[0]
        txt = extract(src)
        dst = os.path.join(OUTDIR, name)
        with open(dst, "w", encoding="utf-8") as f:
            f.write(txt)
        nchar = len(txt.replace("\n", "").replace(" ", ""))
        nline = len([l for l in txt.split("\n") if l.strip()])
        print("OK  %-28s  行=%-6d 字=%-8d  <- %s" % (name, nline, nchar, os.path.basename(src)))
        manifest.append({"book": book, "src": src, "out": dst,
                         "lines": nline, "chars": nchar})

    with open(os.path.join(OUTDIR, "黄金标准_清单.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
