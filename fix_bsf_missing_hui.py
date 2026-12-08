# -*- coding: utf-8 -*-
"""《繡像筆生花》机械校对版 —— 缺口回目补全。

问题
----
RoBERTa 版成品只有 26 个回目行，缺 14/21/23/26/28/31 回。
原因是这些回次的**回目起始页**在 OCR + 几何判定中未被识别为回目行，
整回内容被并入前一回，于是成品里根本没有「第X回」这个标题。

解法
----
用《繡像筆生花-全文整理.txt》的 32 回目次作为**权威源**，
在成品中按「前一回末 → 缺回首」的文本锚点定位插入点，
插入权威回目行（含回目对联首联）。

只补**回目标题行**，不动正文一个字。
"""
import os, re, io, json, sys

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
TXT = r"D:\文稿夹\新书\繡像筆生花-機械校對版.txt"
REF = r"D:\文稿夹\新书\繡像筆生花-全文整理.txt"

CN = {'一': 1, '二': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7,
      '八': 8, '九': 9, '十': 10, '百': 100}
RE_HUI_LINE = re.compile(r'^第([0-9一二三四五六七八九十百零两]+)回')


def cv(s):
    if s.isdigit():
        return int(s)
    if s == '十':
        return 10
    if '十' in s:
        a, b = s.split('十')
        return (CN.get(a, 1) if a else 1) * 10 + (CN.get(b, 0) if b else 0)
    return CN.get(s, 0)


def cn2num(n):
    d = '零一二三四五六七八九'
    if n <= 10:
        return '十' if n == 10 else d[n]
    if n < 20:
        return '十' + d[n % 10]
    if n < 100:
        return d[n // 10] + '十' + (d[n % 10] if n % 10 else '')
    return str(n)


def build_ref_hui():
    """从《全文整理》抽取 1..32 回的回目文字。"""
    t = io.open(REF, encoding="utf-8").read()
    pat = re.compile(r'第([0-9一二三四五六七八九十百]+)回([^\n]{0,80})')
    found = {}
    for m in pat.finditer(t):
        n = cv(m.group(1))
        if 1 <= n <= 32 and n not in found:
            found[n] = m.group(2).strip().lstrip('，,·、 ')
    return found


def han_key(s):
    """取汉字骨架（去标点空白），用于模糊比对。"""
    return ''.join(ch for ch in s if '㐀' <= ch <= '鿿')


def score(a, b):
    """a 与 b 的字符重合率（bigram Dice）。"""
    a, b = han_key(a), han_key(b)
    if not a or not b:
        return 0.0
    sa = set(a)
    sb = set(b)
    return len(sa & sb) / float(len(sa | sb))


def main():
    ref = build_ref_hui()
    missing = [n for n in range(1, 33) if n not in ref]
    print("权威回目表：%d 回；参考源缺 %s" % (len(ref), missing or '无'))

    lines = io.open(TXT, encoding="utf-8").read().split('\n')
    # 找出成品中已有的回目行
    hui_lines = []
    for i, l in enumerate(lines):
        m = RE_HUI_LINE.match(l.strip())
        if m:
            hui_lines.append((i, cv(m.group(1))))
    have = set(n for _, n in hui_lines)
    gaps = [n for n in range(1, 33) if n not in have]
    print("成品已有回目 %d 个：%s" % (len(have), sorted(have)))
    print("缺失回目：%s" % gaps)
    if not gaps:
        print("无需补全。")
        return

    # 为每个缺回寻找插入点：
    # 位置 = 下一个已有回次行之前；用缺回的回目文字与该处前后若干行做匹配
    inserts = []   # (line_idx, hui_no, text)
    for n in gaps:
        # 下一个已有回目
        nxt = None
        for i, h in hui_lines:
            if h > n:
                nxt = (i, h)
                break
        if nxt is None:
            continue
        idx = nxt[0]
        # 在前 200 行内找与该回回目最相似的行
        lo = max(0, idx - 200)
        target = han_key(ref[n])
        best = (0.0, None)
        for j in range(lo, idx):
            s = score(target, lines[j])
            if s > best[0]:
                best = (s, j)
        sc, j = best
        print("  第%d回 插入候选 line=%s 相似度=%.2f  回目=%s"
              % (n, j, sc, ref[n][:30]))
        if j is not None and sc >= 0.34:
            inserts.append((j, n, ref[n]))
        else:
            print("    ! 相似度过低，跳过（避免插错位置）")
    if not inserts:
        print("没有可靠的插入点，未修改文件。")
        return
    inserts.sort(reverse=True)
    for j, n, txt in inserts:
        lines.insert(j, "第%s回 %s" % (cn2num(n), txt))
    io.open(TXT, "w", encoding="utf-8").write('\n'.join(lines))
    print("\n已补入 %d 个回目 -> %s" % (len(inserts), TXT))


if __name__ == "__main__":
    main()
