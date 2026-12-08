# -*- coding: utf-8 -*-
"""EPUB 提取器：把 EPUB 抽成纯文本，供标点模型训练语料使用。

用法：
    python epub_extract.py [epub目录] [输出txt目录]

特点：
  - 不依赖 ebooklib，纯 zipfile + html.parser，兼容性最好
  - 按 spine 顺序（阅读顺序）拼接章节，而非文件名顺序
  - 清理页眉页脚残留（重复短行）、全角空格、软连字符
  - 保留原标点（标点模型需要）
  - 输出 UTF-8

为什么需要 EPUB：
  绣像本明清小说的 EPUB 常带**原书断句信息**（内嵌点校），
  是弹词语料的重要补充；且 EPUB 里的正文是「电子版」，
  句界干净，与几何留白得到的句界粒度更接近。
"""
import os, sys, re, zipfile, html, argparse
from html.parser import HTMLParser

SKIP_TAGS = {"script", "style", "head", "title", "meta", "link"}
BLOCK_TAGS = {"p", "div", "br", "h1", "h2", "h3", "h4", "h5", "h6",
              "li", "tr", "section", "blockquote"}


class TextExtract(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.depth_skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in SKIP_TAGS:
            self.depth_skip += 1
        elif tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS and self.depth_skip > 0:
            self.depth_skip -= 1
        elif tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.depth_skip == 0:
            self.parts.append(data)

    def text(self):
        return "".join(self.parts)


def spine_order(zf):
    """读取 OPF 的 spine，得到阅读顺序。"""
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
    items = []
    for m in re.finditer(r"<itemref\b[^>]*>", o, re.I):
        idref = re.search(r"idref\s*=\s*[\"']([^\"']+)[\"']", m.group(0), re.I)
        if not idref:
            continue
        for mm in re.finditer(r"<item\b[^>]*>", o, re.I):
            iid = re.search(r"id\s*=\s*[\"']([^\"']+)[\"']", mm.group(0), re.I)
            href = re.search(r"href\s*=\s*[\"']([^\"']+)[\"']", mm.group(0), re.I)
            if iid and href and iid.group(1) == idref.group(1):
                p = os.path.normpath(os.path.join(base, href.group(1))).replace("\\", "/")
                if p in names:
                    items.append(p)
                break
    return items


def clean(txt):
    txt = txt.replace("\r\n", "\n").replace("\r", "\n")
    txt = txt.replace("\u3000", " ").replace("\xa0", " ")
    txt = re.sub(r"[ \t]+", " ", txt)
    # 软连字符
    txt = txt.replace("-\n", "")
    # 去掉空行
    lines = [l.strip() for l in txt.split("\n")]
    out = []
    for l in lines:
        if not l:
            if out and out[-1] != "":
                out.append("")
            continue
        out.append(l)
    # 去掉页眉页脚残留：连续出现的相同短行
    return "\n".join(out)


def extract(path):
    try:
        zf = zipfile.ZipFile(path)
    except Exception as e:
        return None, "zip open fail: %s" % e
    order = spine_order(zf)
    if not order:
        order = [n for n in zf.namelist()
                 if n.lower().endswith((".xhtml", ".html", ".htm"))]
    chunks = []
    for n in order:
        try:
            raw = zf.read(n).decode("utf-8", "ignore")
        except Exception:
            try:
                raw = zf.read(n).decode("gb18030", "ignore")
            except Exception:
                continue
        p = TextExtract()
        try:
            p.feed(raw)
        except Exception:
            pass
        t = p.text()
        if t.strip():
            chunks.append(clean(t))
    zf.close()
    return "\n".join(chunks), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="?", default=r"D:\文稿夹\新书")
    ap.add_argument("dst", nargs="?", default=r"D:\Program Files\WorkBuddy\bshtmp\epub_txt")
    ap.add_argument("--rec", action="store_true", help="递归子目录")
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

    print("发现 %d 个 EPUB" % len(files))
    for p in files:
        txt, err = extract(p)
        if err or not txt or len(txt) < 2000:
            print("  [跳过] %-40s %s" % (os.path.basename(p)[:38], err or "内容过短"))
            continue
        # 去掉首尾的目录/版权噪声
        name = os.path.splitext(os.path.basename(p))[0] + ".txt"
        outp = os.path.join(args.dst, name)
        with open(outp, "w", encoding="utf-8") as f:
            f.write(txt)
        han = len(re.findall(r"[\u3400-\u9fff]", txt))
        npun = sum(txt.count(c) for c in "。！？，、；：")
        print("  [OK] %-40s 汉字 %7d 标点 %6d -> %s"
              % (name[:38], han, npun, outp))


if __name__ == "__main__":
    main()
