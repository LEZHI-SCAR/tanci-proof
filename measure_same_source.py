# -*- coding: utf-8 -*-
"""OCR 版与成品同源率 —— **跨行字符流**测量（修正版）。

v1 的问题：按「段落」切 K-gram，长段因断行位置与成品不同，
K=6 片段跨过断行点就整段失配 -> 出现「短段 1.000 / 长段 0.000」的现象。

修正：把两侧都展开成**连续的汉字流**再取 K-gram，
这样断行差异不再影响。再用多个 K 值（3/4/5/6）交叉验证，
并用**滑动窗口命中率**（对每个 OCR 段落，查它是否出现在成品字符流中）来
定位「哪些段落能对上、哪些对不上」。
"""
import os, sys, io, re, json, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import paths

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
RE_TAG = re.compile(r"<[^>]+>")
RE_PAGE = re.compile(r"^\[[^\]]+\]\s*$")
RE_URL = re.compile(r"<url>.*?</url>", re.S)


def clean_line(raw):
    s = RE_URL.sub("", raw)
    s = RE_TAG.sub("", s)
    for a, b in (("&nbsp;", " "), ("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">")):
        s = s.replace(a, b)
    return s.strip()


def parse_file(path):
    paras = []
    with io.open(path, encoding="utf-8") as f:
        for raw in f:
            raw = raw.rstrip()
            if not raw.strip():
                continue
            if RE_PAGE.match(raw.strip()):
                continue
            s = clean_line(raw)
            if not s:
                continue
            if "<figure>" in raw and "<p>" not in raw:
                continue
            h = "".join(HAN.findall(s))
            if len(h) >= 4:
                paras.append({"text": s, "han": h})
    return paras


def main():
    d = r"D:\文稿夹\新书\繡像筆生花-邱心如"
    ocr_files = sorted(f for f in os.listdir(d)
                        if f[:2] in ("01", "02", "03", "04") and f.endswith(".txt"))
    paras = []
    for f in ocr_files:
        ps = parse_file(os.path.join(d, f))
        for p in ps:
            p["file"] = f
        paras.extend(ps)
    print("OCR 有效段落 %d, 汉字 %d" % (len(paras), sum(len(p["han"]) for p in paras)))

    target = paths.find("繡像筆生花-機械校對版.txt")
    tlines = io.open(target, encoding="utf-8").read().split("\n")
    ttext = "".join("".join(HAN.findall(x)) for x in tlines)
    print("成品汉字 %d" % len(ttext))

    ocr_text = "".join(p["han"] for p in paras)
    print("OCR  汉字 %d" % len(ocr_text))

    # ---------- 多 K 值 K-gram 集合比对 ----------
    print()
    print("=" * 76)
    print("跨行字符流 K-gram 命中率")
    print("=" * 76)
    for K in (3, 4, 5, 6, 8):
        tset = set(ttext[i:i + K] for i in range(len(ttext) - K + 1))
        oset = set(ocr_text[i:i + K] for i in range(len(ocr_text) - K + 1))
        inter = len(tset & oset)
        print("  K=%d  成品唯一 %-7d OCR唯一 %-7d 交集 %-7d  OCR覆盖率 %.4f  成品覆盖率 %.4f"
              % (K, len(tset), len(oset), inter,
                 inter / float(len(oset)), inter / float(len(tset))))

    # ---------- 逐段落滑窗命中率 ----------
    print()
    print("=" * 76)
    print("逐段落滑窗命中率（段落长 20 字，步长 10）")
    print("=" * 76)
    W, STEP = 20, 10
    tset20 = set(ttext[i:i + W] for i in range(len(ttext) - W + 1))

    def para_rate(h):
        if len(h) < W:
            return (1.0 if h and h in ttext else 0.0), 1
        hits = 0
        tot = 0
        for i in range(0, len(h) - W + 1, STEP):
            tot += 1
            if h[i:i + W] in tset20:
                hits += 1
        return hits / float(tot), tot

    rates = []
    for p in paras:
        r, t = para_rate(p["han"])
        rates.append((r, p["file"], p["han"]))
    rates.sort()
    tot_w = sum(1 for p in paras if len(p["han"]) >= W)
    good = sum(1 for r, f, h in rates if r >= 0.8)
    part = sum(1 for r, f, h in rates if 0.2 <= r < 0.8)
    bad = sum(1 for r, f, h in rates if r < 0.2)
    print("  长段(>=20字) 共 %d:  高命中(>=0.8) %d, 部分 %.2f~0.8 %d, 低(<0.2) %d"
          % (tot_w, good, 0.2, part, bad))
    print("  命中率分布:")
    hist = collections.Counter()
    for r, f, h in rates:
        hist[min(9, int(r * 10))] += 1
    for b in range(10):
        c = hist.get(b, 0)
        bar = "#" * int(40 * c / max(1, max(hist.values())))
        print("     %.1f-%.1f : %5d %s" % (b / 10.0, (b + 1) / 10.0, c, bar))

    print()
    print("  完全命中(1.000)的段落样例:")
    for r, f, h in rates[-8:]:
        print("     %.3f %s" % (r, h[:50]))
    print()
    print("  完全不命中的段落样例:")
    for r, f, h in rates[:8]:
        print("     %.3f %s" % (r, h[:50]))

    # ---------- 全文级：滑窗覆盖率 ----------
    print()
    print("=" * 76)
    print("全文滑窗覆盖率（OCR 全文按 20 字窗口查成品）")
    print("=" * 76)
    hits = 0
    tot = 0
    for i in range(0, len(ocr_text) - W + 1, STEP):
        tot += 1
        if ocr_text[i:i + W] in tset20:
            hits += 1
    print("  窗口 %d, 命中 %d / %d = %.4f" % (W, hits, tot, hits / float(tot)))


if __name__ == "__main__":
    main()
