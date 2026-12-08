# -*- coding: utf-8 -*-
"""解析识典古籍的 ALTO XML OCR 输出。

发现
----
`D:\\文稿夹\\新书` 下「识典古籍OCR_*.txt」**不是纯文本**，而是 ALTO XML：
    [594715_00002 00000A]
    <p><figure><url>..._figure/....png</url></figure>
    <String CONTENT="..."/>
它同时携带三样东西：
  1. 文字（<String CONTENT>）
  2. **每个 TextLine 的 VPOS/HPOS** —— 版面几何
  3. <figure> 里的**绣像图片路径** —— 可用于图文对照

本模块把 ALTO 转成：
  * 纯文本行序列（含标点，若 OCR 保留）
  * 每行的几何坐标（供竖排列重建）
  * 绣像清单
"""
import config_paths as _cfg
import os
import re
import xml.etree.ElementTree as ET


def parse_alto(path):
    """-> dict{lines:[(text, hp, vp, w, h)], figures:[url], pages:n}"""
    raw = open(path, encoding="utf-8", errors="replace").read()
    # ALTO 片段可能没有 XML 声明、可能被多次拼接
    lines, figures = [], []
    pages = 0
    try:
        root = ET.fromstring(raw)
        tree = root.iter()
        for el in tree:
            tag = el.tag.split("}")[-1]
            if tag == "Page":
                pages += 1
            elif tag == "String":
                c = el.get("CONTENT")
                if c is None:
                    continue
                hp = el.get("HPOS")
                vp = el.get("VPOS")
                w = el.get("WIDTH")
                h = el.get("HEIGHT")
                lines.append((c,
                              int(hp) if hp and hp.isdigit() else -1,
                              int(vp) if vp and vp.isdigit() else -1,
                              int(w) if w and w.isdigit() else 0,
                              int(h) if h and h.isdigit() else 0))
            elif tag == "url" and el.text:
                figures.append(el.text.strip())
    except ET.ParseError:
        # 退化：正则抽取
        for m in re.finditer(r'<String\s+CONTENT="([^"]*)"'
                             r'(?:\s+HPOS="(\d+)")?'
                             r'(?:\s+VPOS="(\d+)")?', raw):
            lines.append((m.group(1),
                          int(m.group(2)) if m.group(2) else -1,
                          int(m.group(3)) if m.group(3) else -1, 0, 0))
        for m in re.finditer(r"<url>([^<]+)</url>", raw):
            figures.append(m.group(1).strip())
        pages = raw.count("<Page ")
    return {"lines": lines, "figures": figures, "pages": pages}


def group_by_page(lines):
    """ALTO 里 Page 之间没有标记的话退化为整体一组。"""
    return [lines]


def text_of(lines):
    return "".join(t for t, _, _, _, _ in lines)


def main():
    import collections
    import sys
    NEWBOOK = _cfg.NEWBOOK
    samples = [
        (os.path.join(NEWBOOK, "天雨花-陶贞怀",
                      "民国二十三年(1934)标点排印本",
                      "01_识典古籍OCR_天雨花-陶贞怀_民国二十三年(1934)标点排印本_01_天雨花_第一卷.txt"),
         "天雨花 民国本 第一卷"),
        (os.path.join(NEWBOOK, "玉钏缘",
                      "01_识典古籍OCR_玉钏缘_卷一上.txt"),
         "玉钏缘 卷一上"),
    ]
    for p, tag in samples:
        if not os.path.exists(p):
            print("[跳过]", p)
            continue
        d = parse_alto(p)
        ls = d["lines"]
        print("=== %s ===" % tag)
        print("   文本单元 %d  绣像 %d  页 %d"
              % (len(ls), len(d["figures"]), d["pages"]))
        c = collections.Counter(ch for t, _, _, _, _ in ls for ch in t
                                if ch in "，。？！；：、")
        print("   标点分布:", c.most_common(8))
        print("   前 20 单元:", [t for t, _, _, _, _ in ls[:20]])
        if d["figures"]:
            print("   绣像样例:", d["figures"][:3])
        has_pos = sum(1 for _, hp, vp, _, _ in ls if hp >= 0 and vp >= 0)
        print("   带坐标的单元: %d / %d" % (has_pos, len(ls)))


if __name__ == "__main__":
    main()
