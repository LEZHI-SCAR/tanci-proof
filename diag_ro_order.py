# -*- coding: utf-8 -*-
"""诊断识典古籍 OCR 的**字序错乱**假设。

观察：命中率 0 的段落首字多为生僻扩展区汉字（㕶 㣊 㤺 㥃 㧶 䅃 䍜），
这些字在 CJK 扩展区，提示竖排版面中**双行小字（夹注）**被 OCR 混入。

验证方法：
1. 统计命中/未命中段落的首字分布，看是否集中在扩展区
2. 对未命中段落，尝试**去掉扩展区字**后重测命中率
3. 检查这些段落是否含「（…）」夹注括号
4. 检查段落是否呈「正常句 + 乱码块」交替的结构
"""
import os, sys, io, re, json, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import paths

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
BASE_HAN = re.compile(r"[\u4e00-\u9fff]")
EXT_HAN = re.compile(r"[\u3400-\u4dbf]")
RE_TAG = re.compile(r"<[^>]+>")
RE_PAGE = re.compile(r"^\[[^\]]+\]\s*$")
RE_URL = re.compile(r"<url>.*?</url>", re.S)
W, STEP = 20, 10


def clean_line(raw):
    s = RE_URL.sub("", raw)
    s = RE_TAG.sub("", s)
    return s.strip()


def parse_file(path):
    paras = []
    with io.open(path, encoding="utf-8") as f:
        for raw in f:
            raw = raw.rstrip()
            if not raw.strip() or RE_PAGE.match(raw.strip()):
                continue
            s = clean_line(raw)
            if not s or ("<figure>" in raw and "<p>" not in raw):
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
        paras.extend(parse_file(os.path.join(d, f)))

    target = paths.find("繡像筆生花-機械校對版.txt")
    tlines = io.open(target, encoding="utf-8").read().split("\n")
    ttext = "".join("".join(HAN.findall(x)) for x in tlines)
    tset20 = set(ttext[i:i + W] for i in range(len(ttext) - W + 1))
    ttext_base = "".join(BASE_HAN.findall(ttext))
    tset20b = set(ttext_base[i:i + W] for i in range(len(ttext_base) - W + 1))

    def rate(h, tset):
        if len(h) < W:
            return 1.0 if h and h in ttext else 0.0
        hits = 0
        tot = 0
        for i in range(0, len(h) - W + 1, STEP):
            tot += 1
            if h[i:i + W] in tset:
                hits += 1
        return hits / float(tot)

    # ---- 1. 首字分布 ----
    print("=" * 78)
    print("1. 段落首字分布（扩展区 vs 基本区）")
    print("=" * 78)
    hit_first = collections.Counter()
    miss_first = collections.Counter()
    for p in paras:
        h = p["han"]
        if len(h) < W:
            continue
        r = rate(h, tset20)
        c = hit_first if r >= 0.8 else (miss_first if r < 0.2 else None)
        if c is not None:
            c[h[0]] += 1
    he = sum(v for k, v in hit_first.items() if EXT_HAN.match(k))
    me = sum(v for k, v in miss_first.items() if EXT_HAN.match(k))
    print("  命中段首字: 扩展区 %d / 共 %d" % (he, sum(hit_first.values())))
    print("  未命中段首字: 扩展区 %d / 共 %d" % (me, sum(miss_first.values())))

    # ---- 2. 去掉扩展区字后重测 ----
    print()
    print("=" * 78)
    print("2. 去掉扩展区字后的命中率")
    print("=" * 78)
    n = 0
    hit2 = 0
    part2 = 0
    for p in paras:
        h = p["han"]
        if len(h) < W:
            continue
        n += 1
        hb = "".join(BASE_HAN.findall(h))
        r = rate(hb, tset20b)
        if r >= 0.8:
            hit2 += 1
        elif r >= 0.2:
            part2 += 1
    print("  长段 %d: 命中 %d (%.3f), 部分 %d" % (n, hit2, hit2 / float(n), part2))

    # ---- 3. 含夹注括号的段落 ----
    print()
    print("=" * 78)
    print("3. 含「（…）」夹注的段落占比与命中率")
    print("=" * 78)
    with_paren = [p for p in paras if "（" in p["text"] or "(" in p["text"]]
    without = [p for p in paras if p not in with_paren]
    for name, lst in (("含夹注", with_paren), ("无夹注", without)):
        n2 = sum(1 for p in lst if len(p["han"]) >= W)
        h2 = sum(1 for p in lst if len(p["han"]) >= W and rate(p["han"], tset20) >= 0.8)
        print("  %s: 段落 %d, 长段 %d, 命中 %d (%.3f)"
              % (name, len(lst), n2, h2, h2 / float(max(1, n2))))

    # ---- 4. 未命中段落的结构：是否「正常段 + 乱码块」 ----
    print()
    print("=" * 78)
    print("4. 未命中长段的结构分析")
    print("=" * 78)
    miss = [p for p in paras if len(p["han"]) >= W and rate(p["han"], tset20) < 0.2]
    # 取每段中「能单独命中成品的最长片段」，看它有多长
    frag_lens = []
    for p in miss[:4000]:
        h = p["han"]
        best = 0
        for i in range(0, len(h) - 8):
            for L in (20, 16, 12, 10, 8):
                if i + L <= len(h) and h[i:i + L] in tset20b if L == 20 else False:
                    pass
        # 简化：贪心扫 10 字窗
        i = 0
        while i < len(h) - 10:
            if h[i:i + 10] in tset20b:
                j = i
                while j < len(h) - 10 and h[j:j + 10] in tset20b:
                    j += 1
                best = max(best, j - i)
                i = j
            else:
                i += 1
        frag_lens.append(best)
    if frag_lens:
        fl = sorted(frag_lens)
        print("  未命中段内可对齐的连续片段长度: 中位 %d, p75 %d, p90 %d, max %d"
              % (fl[len(fl) // 2], fl[int(len(fl) * 0.75)], fl[int(len(fl) * 0.9)], fl[-1]))
        print("  分布: >=50字 %d, 20-50 %d, 10-20 %d, <10 %d"
              % (sum(1 for x in fl if x >= 50), sum(1 for x in fl if 20 <= x < 50),
                 sum(1 for x in fl if 10 <= x < 20), sum(1 for x in fl if x < 10)))

    # ---- 5. 样例：对齐后的人工可读性 ----
    print()
    print("=" * 78)
    print("5. 样例（原始 OCR 段落）")
    print("=" * 78)
    for p in miss[:6]:
        print("  ORIG: %s" % p["text"][:110])
        print("        %s" % p["han"][:100])
        print()


if __name__ == "__main__":
    main()
