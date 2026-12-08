# -*- coding: utf-8 -*-
"""《繡像筆生花》机械校对版 —— **回目重建 v3**（目次区序列对齐）。

问题
----
成品缺 14/21/23/26/28/31 共 6 个回目行。
根因：卷首目次页里 32 回的回目联句**全都在**，但生成阶段的
「剔除目录条目」把目次区的回号行也删了；同时正文里这 6 回的
回目标题行未被检测到，整回并入前一回。

关键难点
--------
成品目次区**每回的行数不固定**（有回被 OCR 丢行/并行），
所以不能按「第 i 组 = 第 i 回」的固定步长切分。

解法
----
把「成品目次区的每一行」当作一个待匹配序列，
用 **Needleman-Wunsch 序列对齐** 与「权威 32 回的联句序列」匹配：
  * 权威回 i 的首联 -> 成品中与之最相似的行
  * 允许成品侧插入/删除（对应 OCR 丢行/并行）
匹配后，缺回的第 i 回的首联位置即插入锚点。
"""
import os, re, io, sys

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
TXT = r"D:\文稿夹\新书\繡像筆生花-機械校對版.txt"
REF = r"D:\文稿夹\新书\繡像筆生花-全文整理.txt"

CN = {'一': 1, '二': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7,
      '八': 8, '九': 9, '十': 10, '百': 100}
RE_HUI_LINE = re.compile(r'^第([0-9一二三四五六七八九十百零两]+)回')
# 权威目录区：每回一行，形如「第十四回送行旌少霞别明往香士生」
RE_TOC = re.compile(r'^第([0-9一二三四五六七八九十百]+)回([^\n]{0,60})$')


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


def han(s):
    return ''.join(ch for ch in s if '㐀' <= ch <= '鿿')


def sim(a, b):
    """字符集合 Dice 相似度。"""
    sa, sb = set(han(a)), set(han(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def nw_align(A, B, simf):
    """Needleman-Wunsch：返回 (匹配对列表 [(ia, ib)], )。

    A 为权威序列，B 为成品序列。gap 罚分 -0.35。
    """
    n, m = len(A), len(B)
    GAP = -0.35
    dp = np.zeros((n + 1, m + 1), dtype=np.float32)
    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] + GAP
    for j in range(1, m + 1):
        dp[0][j] = dp[0][j - 1] + GAP
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            s = simf(A[i - 1], B[j - 1])
            dp[i][j] = max(dp[i - 1][j - 1] + s,
                           dp[i - 1][j] + GAP,
                           dp[i][j - 1] + GAP)
    # 回溯
    pairs = []
    i, j = n, m
    while i > 0 and j > 0:
        s = simf(A[i - 1], B[j - 1])
        if abs(dp[i][j] - (dp[i - 1][j - 1] + s)) < 1e-5:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif abs(dp[i][j] - (dp[i - 1][j] + GAP)) < 1e-5:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def main():
    import numpy as np
    lines = io.open(TXT, encoding="utf-8").read().split('\n')
    ref = io.open(REF, encoding="utf-8").read().split('\n')

    # 权威目次（1..32，每回取第一次出现）
    seen = {}
    for l in ref:
        m = RE_TOC.match(l.strip())
        if m:
            n = cv(m.group(1))
            if 1 <= n <= 32 and n not in seen:
                seen[n] = m.group(2).strip().lstrip('，,·、 ')
    if len(seen) < 32:
        print("权威目次不足：%d" % len(seen))
        return
    auth = [seen[n] for n in range(1, 33)]
    print("权威目次 %d 回" % len(auth))

    # 成品目次区：line 21 起、到正文开始前
    # 联句特征：无标点、4~8 个汉字
    def is_verse(l):
        s = l.strip()
        if not s:
            return False
        if re.search(r'[，。？！：；、「」『』《》]', s):
            return False
        h = han(s)
        return 4 <= len(h) <= 9 and len(h) == len(s)

    toc_idx = [i for i in range(15, 90) if is_verse(lines[i])]
    if len(toc_idx) < 30:
        print("目次区候选不足：%d" % len(toc_idx))
        return
    toc_lines = [lines[i].strip() for i in toc_idx]
    print("目次区候选行 %d 条（line %d~%d）" % (len(toc_lines), toc_idx[0], toc_idx[-1]))

    pairs = nw_align(auth, toc_lines, sim)
    print("序列对齐匹配 %d 对" % len(pairs))
    print("\n%-4s %-30s %-24s %s" % ("回", "权威回目", "成品行", "相似度"))
    matched = {}
    for ia, ib in pairs:
        s = sim(auth[ia], toc_lines[ib])
        flag = "" if s >= 0.30 else "  <低"
        print("%-4d %-30s %-24s %.2f%s"
              % (ia + 1, auth[ia][:14], toc_lines[ib][:12], s, flag))
        matched[ia + 1] = (toc_idx[ib], toc_lines[ib], s)

    # 正文已有回目
    hui_at = {}
    for i, l in enumerate(lines):
        m = RE_HUI_LINE.match(l.strip())
        if m:
            hui_at.setdefault(cv(m.group(1)), i)
    missing = [n for n in range(1, 33) if n not in hui_at]
    print("\n正文已有回目 %d，缺 %s" % (len(hui_at), missing))

    # ---- 插入：在正文中定位该回首联的位置
    inserts = []
    for n in missing:
        if n not in matched:
            print("  第%d回 目次区未匹配到" % n)
            continue
        _, verse, s = matched[n]
        key = han(verse)[:3]
        cands = [i for i in range(toc_idx[-1] + 1, len(lines))
                 if key and key in han(lines[i])]
        if not cands:
            print("  第%d回 正文未找到锚点 '%s'" % (n, key))
            continue
        inserts.append((cands[0], n, verse))
        print("  第%d回 锚点 '%s' -> line %d（候选%d个）"
              % (n, key, cands[0], len(cands)))

    if not inserts:
        print("\n无可用插入点，未修改文件。")
        return
    inserts.sort(reverse=True)
    for ins, n, verse in inserts:
        lines.insert(ins, "第%s回 %s" % (cn2num(n), verse))
    io.open(TXT, "w", encoding="utf-8").write('\n'.join(lines))
    print("\n已插入 %d 个回目行 -> %s" % (len(inserts), TXT))


if __name__ == "__main__":
    import numpy as np
    main()
