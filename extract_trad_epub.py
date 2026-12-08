# -*- coding: utf-8 -*-
"""抽取《新书》目录下的繁体 EPUB 为纯文本语料。

用途：
  1. 训练/微调标点模型（RoBERTa）—— 繁体白话小说的标点习惯
     与《再生缘》基准有差异，需要扩充语料；
  2. 繁体常用字表 —— 帮助繁体 OCR 后的简繁统一与异体归一。

输出：work/trad_corpus/epub/<书名>.txt
"""
import os
import config_paths as _cfg
import os, re, sys, json, zipfile, glob, time

BASE = _cfg.BASE
NEWBOOK = _cfg.NEWBOOK
OUTDIR = os.path.join(BASE, "work", "trad_corpus", "epub")


def html_text(raw):
    t = raw.decode("utf-8", errors="ignore")
    t = re.sub(r"<head[^>]*>.*?</head>", "", t, flags=re.S | re.I)
    t = re.sub(r"<style[^>]*>.*?</style>", "", t, flags=re.S | re.I)
    t = re.sub(r"<script[^>]*>.*?</script>", "", t, flags=re.S | re.I)
    # 块级标签转换行
    t = re.sub(r"<br\s*/?>", "\n", t, flags=re.I)
    t = re.sub(r"</(p|div|h[1-6]|li|tr)>", "\n", t, flags=re.I)
    t = re.sub(r"<[^>]+>", "", t)
    t = (t.replace("&nbsp;", " ").replace("&amp;", "&")
           .replace("&lt;", "<").replace("&gt;", ">")
           .replace("&quot;", '"').replace("&#39;", "'"))
    return t


def extract(path):
    """返回 [(内部文件名, 文本), ...]，按 EPUB spine 顺序。"""
    out = []
    try:
        z = zipfile.ZipFile(path)
    except Exception:
        return out
    names = z.namelist()
    # 优先按 opf 的 spine 顺序
    order = []
    for n in names:
        if n.lower().endswith(".opf"):
            try:
                opf = z.read(n).decode("utf-8", errors="ignore")
                base = os.path.dirname(n)
                for m in re.finditer(r'href="([^"]+\.x?html?)"', opf, re.I):
                    h = m.group(1)
                    if base:
                        h = base + "/" + h
                    h = h.replace("//", "/")
                    if h in names:
                        order.append(h)
            except Exception:
                pass
    htmls = [n for n in names
             if n.lower().endswith((".xhtml", ".html", ".htm"))]
    seen = set()
    seq = []
    for h in order + sorted(htmls):
        if h in seen or h not in names:
            continue
        seen.add(h)
        seq.append(h)
    for h in seq:
        try:
            raw = z.read(h)
        except Exception:
            continue
        t = html_text(raw)
        t = re.sub(r"[ \t　]+", " ", t)
        t = re.sub(r"\n\s*\n+", "\n", t).strip()
        if t:
            out.append((h, t))
    return out


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    files = sorted(glob.glob(os.path.join(NEWBOOK, "*.epub")))
    total = 0
    manifest = []
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        outp = os.path.join(OUTDIR, name + ".txt")
        if os.path.exists(outp) and os.path.getsize(outp) > 1000:
            n = len(re.sub(r"\s", "", io_read(outp)))
            manifest.append({"source": name, "chars": n, "cached": True})
            total += n
            print("cached %-40s %d" % (name, n))
            continue
        parts = extract(f)
        text = "\n".join(t for _, t in parts)
        n = len(re.sub(r"\s", "", text))
        if n < 200:
            continue
        with open(outp, "w", encoding="utf-8") as fh:
            fh.write(text)
        manifest.append({"source": name, "chars": n, "files": len(parts)})
        total += n
        print("extract %-40s %8d chars  %d files" % (name, n, len(parts)))
    mp = os.path.join(BASE, "work", "trad_corpus", "manifest_epub.json")
    json.dump({"books": manifest, "total_chars": total,
               "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")},
              open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n合计 %d 字, %d 本 -> %s" % (total, len(manifest), OUTDIR))


def io_read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


if __name__ == "__main__":
    main()
