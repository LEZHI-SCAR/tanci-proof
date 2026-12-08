# -*- coding: utf-8 -*-
"""竖排小字本 OCR 的**列重建**通用模块。

问题
----
明清弹词/抄本多为**竖排小字本**：一叶两半叶，每半叶 3 段 × 3 列，
每列固定 5 字（部分为 7 字、10 字，视刻本而定）。
RapidOCR 按**检测框**输出，行长 2–9 字不等且**跨列交错**，
直接按行拼接会得到乱序文本 —— 曾被误判为「不同底本」。

解法
----
版式是**固定的**：每列恰好 K 字。
把页内 OCR 文本**按 K 字重新切分**，即还原出正确的竖列序列。

实例验证（《再生缘》NLC 抄本，页图逐张核验）
    重建前: 「色二十生绿再生緣奏思词臧書示坐芸意憶時每寻開新横采華濃里...」
    重建后: 「色二十生綠 | 再生緣奏思 | 詞臧書示坐 | 芸意憶時每 | 尋開新横采 | ...」
    页图右下角竖列: 「翼域來朝真大 / 治江山博至 / 元朝帝九重 ...」—— 与重建块对应

适用
----
* 弹词抄本（NLC 抄本、CADAL 全传）
* 三言二拍、明清传奇的小字本
* 任何「每列固定字数」的竖排刻本

用法
----
    import col_rebuild
    text, stats = col_rebuild.rebuild_file(path, colchars=5)
"""
import os
import re
import glob
import json
import collections

RE_HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
RE_PAGE = re.compile(r"=+\s*第\s*(\d+)\s*页\s*=+")
RE_NEG = re.compile(r"无识别文字|無識別文字")


def read(p):
    return open(p, encoding="utf-8", errors="ignore").read()


def raw_pages(path):
    """-> [(页号, [OCR 行, ...])]。兼容 RapidOCR 的页边界标记。"""
    raw = read(path)
    parts = RE_PAGE.split(raw)
    out = []
    # parts[0] 是首个页标之前的残段
    for i in range(2, len(parts), 2):
        try:
            pno = int(parts[i - 1])
        except ValueError:
            continue
        seg = parts[i]
        ls = [ln.strip() for ln in seg.split("\n")
              if RE_HAN.search(ln) and not RE_NEG.search(ln)]
        out.append((pno, ls))
    return out


def rebuild_page(lines, colchars=5):
    """-> (列列表, 该页字符数)。"""
    B = "".join(lines)
    if not B:
        return [], 0
    return [B[i:i + colchars] for i in range(0, len(B), colchars)], len(B)


def rebuild_file(path, colchars=5):
    """-> (重建全文, 统计)。"""
    cols = []
    npage = 0
    nchar = 0
    percol = collections.Counter()
    for pno, ls in raw_pages(path):
        npage += 1
        c, n = rebuild_page(ls, colchars)
        percol[len(c)] += 1
        cols.extend(c)
        nchar += n
    text = "".join(cols)
    stats = {"pages": npage, "chars": nchar, "colchars": colchars,
             "cols_per_page": dict(sorted(percol.items())[:12])}
    return text, stats


def detect_colchars(path, candidates=(5, 6, 7, 8, 9, 10), probe_pages=40):
    """自动推断列长。

    判据：竖排每列等长，故**每页字符数应是列长的整数倍**（近似）。
    选使「各页字符数 % 列长 == 0」的比例最高的列长。
    """
    pages = raw_pages(path)[:probe_pages]
    lens = []
    for pno, ls in pages:
        B = "".join(ls)
        if B:
            lens.append(len(B))
    best = (0, None)
    for c in candidates:
        hit = sum(1 for L in lens if L % c == 0)
        if hit > best[0]:
            best = (hit, c)
    return best[1], {"pages_sampled": len(lens), "lens": lens[:12]}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True, help="txt 文件通配")
    ap.add_argument("--colchars", type=int, default=0, help="0=自动推断")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    files = sorted(glob.glob(args.glob))
    if not files:
        print("没有匹配文件: %s" % args.glob)
        return

    cc = args.colchars
    if cc == 0:
        votes = collections.Counter()
        for p in files[:12]:
            c, _ = detect_colchars(p)
            if c:
                votes[c] += 1
        cc = votes.most_common(1)[0][0] if votes else 5
        print("自动推断列长 = %d 字（投票 %s）" % (cc, dict(votes)))

    all_cols = []
    for p in files:
        txt, st = rebuild_file(p, cc)
        all_cols.append(txt)
    full = "".join(all_cols)

    print("文件 %d，总字 %d" % (len(files), len(full)))
    print("样本: %s" % full[:150])
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(full)
        print("-> %s" % args.out)


if __name__ == "__main__":
    main()
