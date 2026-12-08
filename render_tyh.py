# -*- coding: utf-8 -*-
"""《天雨花》成品渲染 —— 阶段 4 输出

输入：work/book_base.json（60 回分段底稿）
输出：交���目录下的 txt

排版体例（参照《再生缘》《筆生花》机械校对版）：
  * 回目：独立成行，居中不加缩进
  * 回目联句：每联独立成行
  * 韵文（7 字）：每句独立一行，缩进 2 全角空格
  * 散文：连续成段，缩进 2 全角空格，段末以「。」收束

排印本 1934 版本身**无标点**（实测标点占比 0.1%，且为误识），
故标点由阶段 4 的模型补齐 —— 与《筆生花》流程一致。
"""
import os, re, json, sys, collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

WORK = os.path.join(BASE, "books", "tianyuhua_pai")
BASE_JSON = os.path.join(WORK, "work", "book_base.json")
OUT = r"D:\文稿夹\新书\天雨花-機械校對版.txt"

RE_HUI = re.compile(r"^第[0-9一二三四五六七八九十百零两]+回")


def render(chapters, out_path, header_lines=None):
    lines = []
    buf = []
    verse_run = []

    def flush_prose():
        if buf:
            lines.append("　　" + "".join(buf))
            buf.clear()

    def flush_verse():
        if verse_run:
            for t in verse_run:
                lines.append("　　" + t)
            verse_run.clear()

    for ch in chapters:
        n = ch["n"]
        title = ch.get("title") or ""
        lian = ch.get("lian") or []
        flush_prose(); flush_verse()

        # 回目行
        if title:
            lines.append(title)
        # 联句（每联一行）
        for x in lian:
            if x.strip():
                lines.append("　　" + x.strip())

        for para in ch["paras"]:
            for t in para:
                t = t.strip()
                if not t:
                    continue
                if RE_HUI.match(t):
                    flush_prose(); flush_verse()
                    lines.append(t)
                    continue
                if len(t) == 7:
                    flush_prose()
                    verse_run.append(t)
                    continue
                flush_verse()
                buf.append(t)
                if len(buf) >= 24:
                    flush_prose()
    flush_prose(); flush_verse()

    header = header_lines or []
    with open(out_path, "w", encoding="utf-8") as f:
        if header:
            f.write("\n".join(header))
            f.write("\n")
        f.write("\n".join(lines))
        f.write("\n")
    return len(lines)


HEADER = [
    "【機械校對版說明】",
    "本稿以《天雨花》（1934 年標點排印本，四卷 60 回）為文字骨架，",
    "經繁體中文 OCR 模型（ch_PP-OCRv4）逐頁識別（978 頁），",
    "回目結構由卷首目次頁的版面序重建（60 回回目與對聯全數恢復），",
    "再以明清白話小說標點模型補入標點。",
    "",
    "與影印原件的差異：",
    "　一、書名「天雨花」中的繁簡異體已統一；",
    "　二、原文無標點，標點係依上下文語意模型補入；",
    "　三、回目與對聯以目次頁為準，正文回目行與之互校。",
    "",
    "仍屬機器識別，形近字與繁簡異體錯誤在所難免，引用前請核對原件。",
    "",
    "————————————————————————",
    "",
]


def main():
    d = json.load(open(BASE_JSON, encoding="utf-8"))
    chapters = d["chapters"]
    n = render(chapters, OUT, HEADER)
    nchar = sum(len(t) for c in chapters for p in c["paras"] for t in p)
    print("输出 %d 行, 正文 %d 字 -> %s" % (n, nchar, OUT))


if __name__ == "__main__":
    main()
