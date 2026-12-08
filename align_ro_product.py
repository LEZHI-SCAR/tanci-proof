# -*- coding: utf-8 -*-
"""识典古籍 OCR 版 与《筆生花》成品的**字符流级融合**。

已探明的事实：
1. 识典版字序**正确、语义连贯**，带「（…）」原书夹注（我方成品已丢失）
2. 两者**行边界完全不同**（识典=原书竖排列，成品=韵文分句重排）
   => 必须用字符流级对齐，不能按行/按段比对
3. 识典版带原书夹注 => 可作为**字级校对基准**与**语义上下文**

本脚本做：
A. 字符流 K-gram 同源率（跨行，已知偏低）—— 作为基线
B. **稀疏锚点对齐**：找两流共同 K-gram 片段，得到单调映射
C. 量化 OCR 版的**独有内容**（夹注、异体、被我方误识的字）
D. 产出「可提升字数」统计：为融合决策提供依据
"""
import os, sys, io, re, json, bisect, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import paths

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
RE_TAG = re.compile(r"<[^>]+>")
RE_PAGE = re.compile(r"^\[[^\]]+\]\s*$")
RE_URL = re.compile(r"<url>.*?</url>", re.S)
K = 8


def clean_line(raw):
    s = RE_URL.sub("", raw)
    s = RE_TAG.sub("", s)
    return s.strip()


def parse_ocr(path):
    paras = []
    with io.open(path, encoding="utf-8") as f:
        for raw in f:
            raw = raw.rstrip()
            if not raw.strip() or RE_PAGE.match(raw.strip()):
                continue
            s = clean_line(raw)
            if not s or ("<figure>" in raw and "<p>" not in raw):
                continue
            paras.append(s)
    return paras


def main():
    d = r"D:\文稿夹\新书\繡像筆生花-邱心如"
    files = sorted(f for f in os.listdir(d)
                   if f[:2] in ("01", "02", "03", "04") and f.endswith(".txt"))
    paras = []
    for f in files:
        for s in parse_ocr(os.path.join(d, f)):
            paras.append(s)

    # OCR 字符流（去掉夹注括号内容，单独统计）
    ocr_clean = "".join("".join(HAN.findall(p)) for p in paras)
    # 夹注内容
    notes = []
    for p in paras:
        for m in re.finditer(r"[（(]([^）)]*)[）)]", p):
            t = "".join(HAN.findall(m.group(1)))
            if t:
                notes.append(t)
    note_chars = sum(len(x) for x in notes)
    print("OCR 段落 %d, 正文字数 %d, 夹注 %d 条 / %d 字"
          % (len(paras), len(ocr_clean), len(notes), note_chars))

    target = paths.find("繡像筆生花-機械校對版.txt")
    tlines = io.open(target, encoding="utf-8").read().split("\n")
    prod_clean = "".join("".join(HAN.findall(x)) for x in tlines)
    print("成品字数 %d" % len(prod_clean))

    # ---------- 稀疏锚点对齐 ----------
    print()
    print("=" * 78)
    print("稀疏锚点对齐（K=%d）" % K)
    print("=" * 78)
    p_idx = {}
    for i in range(len(prod_clean) - K + 1):
        p_idx.setdefault(prod_clean[i:i + K], i)
    anchors = []
    for i in range(len(ocr_clean) - K + 1):
        g = ocr_clean[i:i + K]
        j = p_idx.get(g)
        if j is not None:
            anchors.append((i, j))
    # 单调过滤（LIS on j）
    import bisect as bi
    tails = []
    tidx = []
    for idx, (i, j) in enumerate(anchors):
        k = bi.bisect_left(tails, j)
        if k == len(tails):
            tails.append(j)
            tidx.append(idx)
        else:
            tails[k] = j
            tidx[k] = idx
    mono = sorted(tidx)
    print("候选锚点 %d, 单调子序列 %d (%.2f%%)"
          % (len(anchors), len(mono), 100.0 * len(mono) / max(1, len(anchors))))

    if mono:
        gaps = [anchors[mono[i + 1]][0] - anchors[mono[i]][0]
                for i in range(len(mono) - 1)]
        gaps.sort()
        print("OCR 侧锚点间距: 中位 %d, p75 %d, p90 %d, p99 %d, max %d"
              % (gaps[len(gaps) // 2], gaps[int(len(gaps) * .75)],
                 gaps[int(len(gaps) * .9)], gaps[int(len(gaps) * .99)], gaps[-1]))
        # 覆盖范围
        print("覆盖 OCR 字符区间: %d..%d / %d (%.1f%%)"
              % (anchors[mono[0]][0], anchors[mono[-1]][0], len(ocr_clean),
                 100.0 * (anchors[mono[-1]][0] - anchors[mono[0]][0]) / len(ocr_clean)))

    # ---------- 分块对齐：逐 200 字块找最佳位置 ----------
    print()
    print("=" * 78)
    print("分块定位（每块 200 字，找成品中最相似位置）")
    print("=" * 78)
    BLK = 200
    STEP = 200
    p_grams = collections.defaultdict(list)
    for i in range(len(prod_clean) - 8 + 1):
        p_grams[prod_clean[i:i + 8]].append(i)
    placed = 0
    unplaced = []
    prev_j = -1
    for bi_ in range(0, len(ocr_clean) - BLK, STEP):
        blk = ocr_clean[bi_:bi_ + BLK]
        votes = collections.Counter()
        for i in range(0, len(blk) - 8 + 1, 8):
            g = blk[i:i + 8]
            for j in p_grams.get(g, ()):
                votes[j - i] += 1
        if not votes:
            unplaced.append((bi_, blk[:60]))
            continue
        jbest = votes.most_common(1)[0][0]
        if jbest > prev_j:
            placed += 1
            prev_j = jbest
        else:
            unplaced.append((bi_, blk[:60]))
    print("块定位成功 %d / %d (%.1f%%)"
          % (placed, len(range(0, len(ocr_clean) - BLK, STEP)),
             100.0 * placed / max(1, len(range(0, len(ocr_clean) - BLK, STEP)))))
    if unplaced:
        print("未定位块样例:")
        for bi_, s in unplaced[:8]:
            print("   @%-8d %s" % (bi_, s))

    # ---------- 夹注信息价值 ----------
    print()
    print("=" * 78)
    print("夹注（原书双行小字）信息价值")
    print("=" * 78)
    print("  夹注 %d 条, 合计 %d 字 (占 OCR 总量 %.2f%%)"
          % (len(notes), note_chars, 100.0 * note_chars / len(ocr_clean)))
    for t in notes[:12]:
        print("     （%s）" % t[:60])

    json.dump({"n_paras": len(paras), "ocr_chars": len(ocr_clean),
               "prod_chars": len(prod_clean),
               "n_notes": len(notes), "note_chars": note_chars,
               "anchors": len(mono)},
              open(os.path.join(BASE, "work", "ro_align_stats.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print()
    print("已写 work/ro_align_stats.json")


if __name__ == "__main__":
    main()
