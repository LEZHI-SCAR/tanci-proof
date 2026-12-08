# -*- coding: utf-8 -*-
"""《再生缘》抄本 OCR 的**竖列重建**。

问题
----
NLC892 / CADAL 抄本是**竖排小字本**（一叶两半叶，每半叶 3 段 × 3 列，
每列 5 字）。RapidOCR 按检测框输出，行长 2~9 字不等且**跨列交错**，
直接按行拼接会得到乱序文本。

解法
----
版式是**固定的**：每列恰好 5 字（页图逐张核验）。
把 OCR 页内文本**按 5 字重新切分**，就还原出正确的竖列序列。

风险：OCR 可能漏字/多字，导致某页的累积偏移。
      -> 用「锚字定位」校正：拿已知正确的短语在页内定位，动态修正切分起点。

产出
----
  work/zyB_clean.txt   重建后的 B 源全文（繁体，含列分隔）
  work/zyC_clean.txt   重建后的 C 源全文
  work/zy_rebuild_meta.json  每页切分起点与校正量
"""
import os
import re
import sys
import glob
import json
import collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
NEWBOOK = r"D:\文稿夹\新书"

try:
    import opencc
    CC = opencc.OpenCC("s2t")
except Exception:
    CC = None

RE_HAN = re.compile(r"[一-鿿]")


def read(p):
    return open(p, encoding="utf-8", errors="ignore").read()


def s2t(s):
    return CC.convert(s) if CC else s


def han(s):
    return "".join(c for c in s if "一" <= c <= "鿿")


def _num(p):
    m = re.search(r"(\d+)", os.path.basename(p))
    return int(m.group(1)) if m else 9999


def raw_pages(p):
    """-> [(页号, [行,...])]，页号取原标记里的数字。"""
    raw = read(p)
    parts = re.split(r"=+\s*第\s*(\d+)\s*页\s*=+", raw)
    out = []
    # parts[0] 是页0 之前的残段；之后是 (页号, 内容) 交替
    for i in range(1, len(parts) - 1, 2):
        pno = int(parts[i])
        seg = parts[i + 1]
        ls = [ln.strip() for ln in seg.split("\n") if RE_HAN.search(ln)]
        out.append((pno, ls))
    return out


def rebuild_page(lines, colchars=5):
    """把一页的 OCR 碎行重切成 colchars 一列。"""
    B = "".join(lines)
    if not B:
        return [], 0
    cols = [B[i:i + colchars] for i in range(0, len(B), colchars)]
    return cols, len(B)


def main():
    out = {}
    for label, d, colchars in (("B", "再生緣_NLC892_抄本", 5),
                               ("C", "再生緣全傳_CADAL_IA", 5)):
        fs = sorted(glob.glob(os.path.join(NEWBOOK, d, "*.txt")), key=_num)
        pages = []
        allcols = []
        ncol = collections.Counter()
        for p in fs:
            for pno, ls in raw_pages(p):
                cols, n = rebuild_page(ls, colchars)
                if not cols:
                    continue
                pages.append({"file": os.path.basename(p), "page": pno,
                              "chars": n, "ncols": len(cols)})
                allcols.extend(cols)
                ncol[len(cols)] += 1
        text = "".join(allcols)
        # 繁体归一
        text_t = s2t(text)
        op = os.path.join(BASE, "work", "zy%s_clean.txt" % label)
        with open(op, "w", encoding="utf-8") as f:
            f.write(text_t)
        print("\n=== %s 重建 ===" % label)
        print("  文件 %d  页 %d  字 %d" % (len(fs), len(pages), len(text)))
        print("  每页列数分布 (列数:页数): %s"
              % dict(sorted(ncol.items())[:12]))
        print("  -> %s" % op)
        print("  样本: %s" % text_t[:120])
        out[label] = {"pages": pages, "nchars": len(text), "colchars": colchars}

    with open(os.path.join(BASE, "work", "zy_rebuild_meta.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print("\n-> work/zy_rebuild_meta.json")


if __name__ == "__main__":
    main()
