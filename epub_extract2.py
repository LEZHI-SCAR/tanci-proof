# -*- coding: utf-8 -*-
"""EPUB 智能提取器 v2：识别绣像插图与题签，只取正文。

背景与依据
----------
《繡像筆生花》影印本每页版式：左右两栏正文，中间（或两侧）嵌绣像，
绣像两侧刻有人名题签（如「正德天子」「張太后」）。
这些题签**不是正文**，误当正文会污染语料与标点训练。

EPUB 里的对应情况（实测 D:\\文稿夹\\新书 下的样本）：
  * 绣像可能是独立章节（`<title>扉页</title>` + 单图，正文≈0 字）
  * 也可能内嵌在正文章节里（每章 5-9 张 <img>，图旁无题签文字）
  * <img alt=""> 通常为空；题签信息可能藏在 <figcaption> 或紧邻图的小字块

策略
----
  1. 以 spine 顺序遍历，按「图密度」把章节分类：
       - 纯图章（含图、正文汉字 <= 阈值）-> 判为绣像/图版章，**跳过**
       - 正文章 -> 保留，但剔除其中的图注块
  2. 剔除规则：
       - <figcaption> / <div class="caption"> 等图注容器
       - <img> 的 alt / title 属性文本
       - 位于 <figure> 内且汉字数很少的段落（视为题签）
  3. 输出纯正文 txt，供标点模型训练用。

命令行
------
    python epub_extract2.py [扫描根目录] [输出目录] [--rec]
"""
import os, re, sys, json, zipfile, argparse, html
from html.parser import HTMLParser

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
DEFAULT_SRC = r"D:\文稿夹\新书"
DEFAULT_DST = os.path.join(BASE, "work", "epub_txt")

RE_HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
RE_IMG = re.compile(r"<img\b[^>]*>", re.I)
RE_FIGCAP = re.compile(r"<(figcaption|caption)\b[^>]*>.*?</\1>", re.I | re.S)
RE_FIG = re.compile(r"<figure\b[^>]*>(.*?)</figure>", re.I | re.S)
RE_ALT = re.compile(r"(?:alt|title)\s*=\s*[\"']([^\"']*)[\"']", re.I)

SKIP_TAGS = {"script", "style", "head", "title", "meta", "link"}
BLOCK_TAGS = {"p", "div", "br", "h1", "h2", "h3", "h4", "h5", "h6",
              "li", "tr", "section", "blockquote", "figcaption", "figure"}


class TextExtract(HTMLParser):
    """抽取正文文本，跳过 script/style/head 与图注容器。"""

    def __init__(self, drop_figures=False):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.skip = 0
        self.drop_figures = drop_figures
        self.in_fig = 0

    def handle_starttag(self, tag, attrs):
        if tag in SKIP_TAGS:
            self.skip += 1
        elif tag == "figure":
            self.in_fig += 1
        elif tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS and self.skip > 0:
            self.skip -= 1
        elif tag == "figure" and self.in_fig > 0:
            self.in_fig -= 1
        elif tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.skip == 0:
            self.parts.append(data)

    def text(self):
        return "".join(self.parts)


def spine_order(zf):
    """按 OPF spine 的阅读顺序返回条目列表。"""
    names = zf.namelist()
    opf = None
    if "META-INF/container.xml" in names:
        try:
            c = zf.read("META-INF/container.xml").decode("utf-8", "ignore")
            m = re.search(r"full-path\s*=\s*[\"']([^\"']+)[\"']", c)
            if m:
                opf = m.group(1)
        except Exception:
            pass
    if opf is None:
        opfs = [n for n in names if n.lower().endswith(".opf")]
        if not opfs:
            return []
        opf = opfs[0]
    try:
        o = zf.read(opf).decode("utf-8", "ignore")
    except Exception:
        return []
    base = os.path.dirname(opf)
    idmap = {}
    for mm in re.finditer(r"<item\b[^>]*>", o, re.I):
        iid = re.search(r"id\s*=\s*[\"']([^\"']+)[\"']", mm.group(0), re.I)
        href = re.search(r"href\s*=\s*[\"']([^\"']+)[\"']", mm.group(0), re.I)
        if iid and href:
            p = os.path.normpath(os.path.join(base, href.group(1))).replace("\\", "/")
            idmap[iid.group(1)] = p
    out = []
    for m in re.finditer(r"<itemref\b[^>]*>", o, re.I):
        idref = re.search(r"idref\s*=\s*[\"']([^\"']+)[\"']", m.group(0), re.I)
        if idref and idref.group(1) in idmap:
            p = idmap[idref.group(1)]
            if p in names:
                out.append(p)
    return out


def strip_image_blocks(raw):
    """从原始 HTML 中剔除图注与图片相关文本。"""
    s = raw
    # 整个 figure 块：若其内汉字很少 -> 视为绣像题签块，丢弃
    def fig_repl(m):
        inner = m.group(1)
        if len(RE_HAN.findall(inner)) <= 12:
            return "\n"
        # 保留其中的正文段落，但去掉 figcaption
        inner = RE_FIGCAP.sub("\n", inner)
        return inner
    s = RE_FIG.sub(fig_repl, s)
    # 剩余 figcaption
    s = RE_FIGCAP.sub("\n", s)
    # img 的 alt/title 文本
    def img_repl(m):
        tag = m.group(0)
        alt = RE_ALT.search(tag)
        if alt and RE_HAN.search(alt.group(1)):
            return "\n"
        return ""
    s = RE_IMG.sub(img_repl, s)
    return s


def chapter_stats(raw):
    n_img = len(RE_IMG.findall(raw))
    body = raw.split("<body", 1)[-1]
    han = len(RE_HAN.findall(re.sub(r"<[^>]+>", "", body)))
    return n_img, han


def clean_text(txt):
    txt = txt.replace("\r\n", "\n").replace("\r", "\n")
    txt = txt.replace("\u3000", " ").replace("\xa0", " ")
    txt = re.sub(r"[ \t]+", " ", txt)
    txt = txt.replace("-\n", "")
    lines = [l.strip() for l in txt.split("\n")]
    out = []
    for l in lines:
        if not l:
            if out and out[-1] != "":
                out.append("")
            continue
        out.append(l)
    return "\n".join(out)


def extract(path, min_han=200):
    """返回 (正文文本, 统计信息)。"""
    try:
        zf = zipfile.ZipFile(path)
    except Exception as e:
        return None, {"error": str(e)}
    order = spine_order(zf)
    if not order:
        order = [n for n in zf.namelist()
                 if n.lower().endswith((".xhtml", ".html", ".htm"))]
    chunks = []
    stats = {"chapters": 0, "image_chapters": 0, "images": 0,
             "captions_removed": 0, "titles": []}
    for n in order:
        try:
            raw = zf.read(n).decode("utf-8", "ignore")
        except Exception:
            try:
                raw = zf.read(n).decode("gb18030", "ignore")
            except Exception:
                continue
        stats["chapters"] += 1
        t = re.search(r"<title>([^<]*)</title>", raw, re.I)
        title = t.group(1).strip() if t else ""
        n_img, han = chapter_stats(raw)
        stats["images"] += n_img
        # 纯图章（绣像/图版）-> 跳过
        if n_img > 0 and han <= 12:
            stats["image_chapters"] += 1
            stats["titles"].append(title)
            continue
        # 统计将被剔除的图注数
        stats["captions_removed"] += len(RE_FIGCAP.findall(raw))
        cleaned = strip_image_blocks(raw)
        p = TextExtract()
        try:
            p.feed(cleaned)
        except Exception:
            pass
        t2 = p.text()
        if not t2.strip():
            continue
        chunks.append(clean_text(t2))
    zf.close()
    return "\n".join(chunks), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="?", default=DEFAULT_SRC)
    ap.add_argument("dst", nargs="?", default=DEFAULT_DST)
    ap.add_argument("--rec", action="store_true")
    ap.add_argument("--report", default=os.path.join(BASE, "work", "epub_report.json"))
    args = ap.parse_args()

    os.makedirs(args.dst, exist_ok=True)
    files = []
    if args.rec:
        for root, _, fns in os.walk(args.src):
            for fn in fns:
                if fn.lower().endswith(".epub"):
                    files.append(os.path.join(root, fn))
    else:
        for fn in os.listdir(args.src):
            if fn.lower().endswith(".epub"):
                files.append(os.path.join(args.src, fn))

    print("扫描 %d 个 EPUB" % len(files))
    report = []
    for p in sorted(files):
        txt, st = extract(p)
        if not txt:
            print("  [失败] %-38s %s" % (os.path.basename(p)[:36], st.get("error")))
            continue
        han = len(RE_HAN.findall(txt))
        if han < 2000:
            print("  [过短] %-38s 汉字 %d" % (os.path.basename(p)[:36], han))
            continue
        name = os.path.splitext(os.path.basename(p))[0] + ".txt"
        outp = os.path.join(args.dst, name)
        with open(outp, "w", encoding="utf-8") as f:
            f.write(txt)
        npun = sum(txt.count(c) for c in "。！？，、；：")
        print("  [OK] %-38s 汉字 %7d 标点 %6d | 章 %3d 图章 %2d 图 %3d 图注 %3d"
              % (name[:36], han, npun, st["chapters"], st["image_chapters"],
                 st["images"], st["captions_removed"]))
        report.append({"file": os.path.basename(p), "out": outp, "han": han,
                       "punct": npun, **st})
    json.dump(report, open(args.report, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("报告 ->", args.report)


if __name__ == "__main__":
    main()
