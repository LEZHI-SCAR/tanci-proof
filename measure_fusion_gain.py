# -*- coding: utf-8 -*-
"""《筆生花》双源融合 —— **以成品为基准**，用识典 OCR 补字。

方向确定（经过多轮验证）：
  成品（我方）字数 851,700，识典 OCR 872,132
  两者**同源**（识典第3回的 diff 尾部完整含我方原文）
  但识典目录区是**竖排双行**，OCR 读出后两个文本交错 -> 不能直接按目录取首联
  正文区则字序正常、语义连贯

因此正确做法：
  **以成品为主干**，用识典 OCR 在**字符流层面**做局部纠错与补充：
  1. 字符流对齐（K-gram 锚点）得到 成品行 <-> 识典位置 的映射
  2. 对每个锚点区间，逐字比较：我方 vs 识典
  3. 不一致处用**上下文投票**决定是否替换
  4. 统计可修正的字数比例 -> 评估融合收益

本脚本先做**对齐可行性**验证与收益测算（不写成品）。
"""
import os, sys, io, re, json, bisect, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import paths

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
RE_TAG = re.compile(r"<[^>]+>")
RE_PAGE = re.compile(r"^\[[^\]]+\]\s*$")
RE_URL = re.compile(r"<url>.*?</url>", re.S)


def clean(raw):
    s = RE_URL.sub("", raw)
    s = RE_TAG.sub("", s)
    return s.strip()


def load_ocr():
    d = r"D:\文稿夹\新书\繡像筆生花-邱心如"
    files = sorted(f for f in os.listdir(d)
                   if f[:2] in ("01", "02", "03", "04") and f.endswith(".txt"))
    paras = []
    for f in files:
        with io.open(os.path.join(d, f), encoding="utf-8") as fh:
            for raw in fh:
                raw = raw.rstrip()
                if not raw.strip() or RE_PAGE.match(raw.strip()):
                    continue
                s = clean(raw)
                if not s or ("<figure>" in raw and "<p>" not in raw):
                    continue
                paras.append((f, s))
    return files, paras


def main():
    files, paras = load_ocr()
    # 目录区（每卷开头 300 段内含"目錄"）先排除，避免交错污染
    toc_texts = set()
    for f, s in paras[:400]:
        toc_texts.add(s)

    body = [(f, s) for f, s in paras if s not in toc_texts]
    ocr_text = "".join("".join(HAN.findall(s)) for f, s in body)
    print("正文段落 %d, 字数 %d" % (len(body), len(ocr_text)))

    target = paths.find("繡像筆生花-機械校對版.txt")
    tlines = io.open(target, encoding="utf-8").read().split("\n")
    prod_text = "".join("".join(HAN.findall(x)) for x in tlines)
    print("成品字数 %d" % len(prod_text))

    # ---------- 字符流对齐 ----------
    for K in (10, 12, 16):
        p_idx = {}
        for i in range(len(prod_text) - K + 1):
            p_idx.setdefault(prod_text[i:i + K], i)
        anchors = []
        for i in range(len(ocr_text) - K + 1):
            j = p_idx.get(ocr_text[i:i + K])
            if j is not None:
                anchors.append((i, j))
        # LIS
        tails, tidx = [], []
        for idx, (i, j) in enumerate(anchors):
            k = bisect.bisect_left(tails, j)
            if k == len(tails):
                tails.append(j); tidx.append(idx)
            else:
                tails[k] = j; tidx[k] = idx
        mono = sorted(tidx)
        cov = 0
        if mono:
            cov = anchors[mono[-1]][0] - anchors[mono[0]][0]
        print("  K=%-3d 候选锚点 %-7d 单调 %-7d 覆盖 OCR %d..%d (%.1f%%)"
              % (K, len(anchors), len(mono),
                 anchors[mono[0]][0] if mono else 0,
                 anchors[mono[-1]][0] if mono else 0,
                 100.0 * cov / len(ocr_text)))
        if K == 12:
            keep = mono
            # 覆盖率（锚点间距分布）
            gaps = [anchors[keep[i + 1]][0] - anchors[keep[i]][0]
                    for i in range(len(keep) - 1)]
            gaps.sort()
            if gaps:
                print("       锚点间距 中位 %d p75 %d p90 %d p99 %d max %d"
                      % (gaps[len(gaps)//2], gaps[int(len(gaps)*.75)],
                         gaps[int(len(gaps)*.9)], gaps[int(len(gaps)*.99)], gaps[-1]))

    # ---------- 用 K=12 的单调锚点做逐字比对 ----------
    K = 12
    p_idx = {}
    for i in range(len(prod_text) - K + 1):
        p_idx.setdefault(prod_text[i:i + K], i)
    anchors = []
    for i in range(len(ocr_text) - K + 1):
        j = p_idx.get(ocr_text[i:i + K])
        if j is not None:
            anchors.append((i, j))
    tails, tidx = [], []
    for idx, (i, j) in enumerate(anchors):
        k = bisect.bisect_left(tails, j)
        if k == len(tails):
            tails.append(j); tidx.append(idx)
        else:
            tails[k] = j; tidx[k] = idx
    keep = sorted(tidx)

    # 区间：相邻锚点之间
    same = 0
    diff = 0
    diff_examples = []
    for idx in range(len(keep) - 1):
        o0, p0 = anchors[keep[idx]]
        o1, p1 = anchors[keep[idx + 1]]
        do = o1 - o0
        dp = p1 - p0
        # 只比对等长且短的区间（长区间说明有插入/删除）
        if do != dp or do > 60:
            continue
        for t in range(do):
            if ocr_text[o0 + t] == prod_text[p0 + t]:
                same += 1
            else:
                diff += 1
                if len(diff_examples) < 25:
                    diff_examples.append((p0 + t, prod_text[p0 + t], ocr_text[o0 + t],
                                         prod_text[max(0, p0+t-6):p0+t+7],
                                         ocr_text[max(0, o0+t-6):o0+t+7]))
    tot = same + diff
    print()
    print("=" * 84)
    print("等长区间逐字比对")
    print("=" * 84)
    print("  比对字数 %d, 相同 %d (%.4f), 不同 %d (%.4f)"
          % (tot, same, same / max(1, tot), diff, diff / max(1, tot)))
    print()
    print("  不同字的样例（我方 -> 识典）：")
    for ppos, a, b, ca, cb in diff_examples:
        print("     %s -> %s   我方…%s…  识典…%s…" % (a, b, ca, cb))


if __name__ == "__main__":
    main()
