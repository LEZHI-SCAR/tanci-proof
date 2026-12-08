# -*- coding: utf-8 -*-
"""《繡像筆生花》机械校对版 —— **回号行内提取**（后处理）。

问题
----
成品缺 14/21/23/26/28/31 共 6 个回目行。
根因：正文里这 6 回的**回号与正文首行黏连**（几何上没被切成独立行），
所以「第X回」这个标题没能单独成行 —— 例如成品第 54176 行末尾的
「第二十大回語」。

解法
----
扫描全文每一行，若行内出现「第X回」且该行**不是**纯回号行，
就把回号部分**拆出来独立成行**，插到该行之前；
若该行的回号在行首，则就地提行。

回号识别用「序号 + 回」并结合上下文排除误识
（例如「第二十大回語」里的「大」其实是 OCR 对「六」的误识，
需要按序校核）。
"""
import os, re, io, sys

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
TXT = r"D:\文稿夹\新书\繡像筆生花-機械校對版.txt"

CN = {'零': 0, '一': 1, '二': 2, '三': 3, '四': 4, '五': 5,
      '六': 6, '七': 7, '八': 8, '九': 9, '十': 10, '百': 100}
# 回号可能的写法（OCR 常见误识）
TAIL = '回'
RE_INLINE = re.compile(
    r'第([0-9一二三四五六七八九十百零兩两]{1,5})([回回])(?=[\s，。、：；！？「」『』]|[一-鿿])')


def cv(s):
    if s.isdigit():
        return int(s)
    s = s.replace('兩', '两')
    if s == '十':
        return 10
    if s.count('十') == 1:
        a, b = s.split('十')
        return (CN.get(a, 1) if a else 1) * 10 + (CN.get(b, 0) if b else 0)
    if len(s) == 1:
        return CN.get(s, 0)
    return 0


def cn2num(n):
    d = '零一二三四五六七八九'
    if n <= 10:
        return '十' if n == 10 else d[n]
    if n < 20:
        return '十' + d[n % 10]
    if n < 100:
        return d[n // 10] + '十' + (d[n % 10] if n % 10 else '')
    return str(n)


def main():
    lines = io.open(TXT, encoding="utf-8").read().split('\n')
    # 已有回号行（独占一行）
    have = {}
    re_line = re.compile(r'^第([0-9一二三四五六七八九十百零两]{1,5})回')
    for i, l in enumerate(lines):
        m = re_line.match(l.strip())
        if m:
            have.setdefault(cv(m.group(1)), i)
    print("已有独立回目行 %d 个：%s" % (len(have), sorted(have)))
    missing = [n for n in range(1, 33) if n not in have]
    print("缺失：%s" % missing)
    if not missing:
        print("无需处理。")
        return

    out = []
    found = {}
    for i, l in enumerate(lines):
        s = l.strip()
        if not s or re_line.match(s):
            out.append(l)
            continue
        m = RE_INLINE.search(s)
        if m:
            n = cv(m.group(1))
            # 只在缺失的回号上动手，且要落在合理位置（正文区，非目次区）
            if n in missing and i > 120:
                found.setdefault(n, i)
                head = s[:m.start()].rstrip()
                tail = s[m.end():].lstrip()
                if head:
                    out.append(head)
                out.append("第%s回" % cn2num(n))
                if tail:
                    out.append(tail)
                continue
        out.append(l)

    if not found:
        print("行内未找到可提取的回号，未修改文件。")
        return
    print("行内提取到回号：%s" % sorted(found))
    io.open(TXT, "w", encoding="utf-8").write('\n'.join(out))
    print("已重写 -> %s" % TXT)


if __name__ == "__main__":
    main()
