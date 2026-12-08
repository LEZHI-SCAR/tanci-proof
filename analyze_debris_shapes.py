# -*- coding: utf-8 -*-
"""回号残骸全量形态分析 —— 区分「回目首行回号」与「版心款回号」。

关键发现（待验证）：
  繡像本版心中央常印「（鱼尾残字）生花/華生 捲N 第M回」，
  其中 M 即该页所属的回数。于是版心款本身是**页级**回号证据，
  覆盖面远大于首行回号。

输出：
  work/debris_shapes.json   形态签名统计
  work/debris_detail.tsv    逐条明细（页/序号/原文/解析数/形态）
"""
import os, re, json, collections

BASE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(BASE, "work")

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")

# OCR 常见形近误认（用于宽松数字解析）
CONF = {
    "士": "十", "吉": "十", "於": "十", "卄": "十", "卅": "十",
    "土": "十", "干": "十", "千": "十", "丰": "十",
    "大": "六", "六": "六", "公": "六", "云": "二", "去": "二",
    "元": "二", "兀": "二", "示": "二", "天": "二",
    "井": "廿", "甘": "廿", "廿": "廿",
    "一": "一", "壹": "一", "壹": "一",
}
DIG = {"零": 0, "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4,
       "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def cn2int(s):
    """宽松中文数字解析：容忍 '吉一'->'十一' 这类替换。"""
    if not s:
        return None
    s = "".join(CONF.get(c, c) for c in s)
    s = s.replace("廿", "二十").replace("卄", "二十").replace("卅", "三十")
    # 阿拉伯数字混入
    if re.fullmatch(r"[0-9]+", s):
        return int(s)
    m = re.fullmatch(r"([0-9]*)[零一二三四五六七八九十百千]*", s)
    if m and m.group(1):
        return int(m.group(1))
    if not re.fullmatch(r"[零一二三四五六七八九十百千兩两]+", s):
        return None
    s = s.replace("兩", "二").replace("两", "二")
    total, section, number = 0, 0, 0
    for ch in s:
        if ch in DIG:
            number = DIG[ch]
        elif ch == "十":
            section += (number if number else 1) * 10
            number = 0
        elif ch == "百":
            section += (number if number else 1) * 100
            number = 0
        elif ch == "千":
            section += (number if number else 1) * 1000
            number = 0
        elif ch == "零":
            number = 0
    total = section + number
    return total or None


RE_SHAPE = [
    ("STRICT", re.compile(r"^第([零一二三四五六七八九十百千兩两0-9]+)回$")),
    ("NUM回", re.compile(r"^([零一二三四五六七八九十百千兩两0-9]+)回$")),
    ("第N回", re.compile(r"第([零一二三四五六七八九十百千兩两0-9]+)回")),
]
# 版心款特征
RE_BANXIN = re.compile(r"(生花|華生|華|花).{0,4}(捲|卷|彙|彙集|集)")
RE_NUMTXT = re.compile(r"[零一二三四五六七八九十百千0-9]{1,6}")


def shape_of(text):
    if RE_SHAPE[0][1].match(text):
        return "STRICT"
    if RE_SHAPE[1][1].match(text):
        return "NUM回"
    if RE_SHAPE[2][1].search(text):
        return "SUBSTR"
    return "OTHER"


def main():
    base = json.load(open(os.path.join(WORK, "book_base.json"), encoding="utf-8"))
    by_p = {int(p["p"]): p for p in base["pages"]}
    deb = json.load(open(os.path.join(WORK, "hui_debris_all.json"), encoding="utf-8"))

    seq = {int(x["hui"]): int(x["page"])
           for x in json.load(open(os.path.join(WORK, "hui_final_seq.json"),
                                   encoding="utf-8"))}
    # 每页属于第几回：按权威首行页单调填充
    hui_of_page = {}
    h = 0
    for p in sorted(by_p):
        while h + 1 in seq and seq[h + 1] <= p:
            h += 1
        hui_of_page[p] = h

    rows = []
    for d in deb:
        p, i, text = d["p"], d["i"], d["text"]
        pg = by_p.get(p)
        if not pg:
            continue
        us = pg["u"]
        # 收集上下文
        ctx_before = us[max(0, i - 2):i]
        ctx_after = us[i + 1:i + 4]
        sh = shape_of(text)
        # 提取数字
        num = None
        for name, rx in RE_SHAPE:
            m = rx.search(text)
            if m:
                num = cn2int(m.group(1))
                break
        banxin = bool(RE_BANXIN.search(text))
        exp = hui_of_page.get(p, 0)
        rows.append({
            "p": p, "i": i, "text": text, "shape": sh, "num": num,
            "banxin": banxin, "exp_hui": exp,
            "match": (num is not None and num == exp),
            "before": [str(x)[:16] for x in ctx_before],
            "after": [str(x)[:20] for x in ctx_after],
        })

    with open(os.path.join(WORK, "debris_detail.tsv"), "w", encoding="utf-8") as f:
        f.write("p\ti\ttext\tshape\tnum\tbanxin\texp_hui\tmatch\tbefore\tafter\n")
        for r in rows:
            f.write("%d\t%d\t%s\t%s\t%s\t%s\t%d\t%s\t%s\t%s\n" % (
                r["p"], r["i"], r["text"], r["shape"], r["num"], r["banxin"],
                r["exp_hui"], r["match"], "|".join(r["before"]),
                "|".join(r["after"])))

    c = collections.Counter((r["shape"], r["banxin"], r["match"]) for r in rows)
    print("=" * 90)
    print("残骸形态 × 是否版心 × 数字是否匹配所属回：")
    for k, v in sorted(c.items(), key=lambda x: -x[1]):
        print("  shape=%-7s banxin=%-5s match=%-5s  %4d 条" % (k[0], k[1], k[2], v))
    print()
    print("仅数字匹配（严格形态）条目：")
    for r in rows:
        if r["shape"] == "STRICT" and r["match"]:
            print("   页%-5d ui%-4d %-16r 回%d" % (r["p"], r["i"], r["text"], r["exp_hui"]))
    print()
    print("版心款样例（含生花/華生+捲）：")
    n = 0
    for r in rows:
        if r["banxin"]:
            print("   页%-5d ui%-4d %-30r num=%s exp=%d" %
                  (r["p"], r["i"], r["text"][:28], r["num"], r["exp_hui"]))
            n += 1
            if n >= 40:
                break
    print()
    print("合计 %d 条，已写 work/debris_detail.tsv" % len(rows))


if __name__ == "__main__":
    main()
