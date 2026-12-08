# -*- coding: utf-8 -*-
"""《繡像筆生花》机械校对版 —— 回目完整性修复（最终版）。

处理两类缺失：
  A. **回号行内嵌**：回号与正文首行黏连 -> 拆出独立行
     （extract_inline_hui.py 已处理 14/26/31）
  B. **回目标题整体缺失**：回号与首联一起丢失（如 21/23/28 回）
     -> 用卷首目次区的联句，在正文对应位置补出
     「第X回」+ 首联

C. **误识剔除**：版心/卷次里的「第X回」不是回目标题
     （如「生花捲三第十四回」实为卷次信息），需剔除。
"""
import os, re, io

TXT = r"D:\文稿夹\新书\繡像筆生花-機械校對版.txt"

CN = {'零': 0, '一': 1, '二': 2, '三': 3, '四': 4, '五': 5,
      '六': 6, '七': 7, '八': 8, '九': 9, '十': 10, '百': 100}
RE_LINE = re.compile(r'^第([0-9一二三四五六七八九十百零两]{1,5})回\s*$')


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

    # ---- A) 剔除误识的回目行
    # 判据（几何法，比上下文正则可靠）：
    #   真回目标题 -> 下一行是**短的联句**（无标点、4~9 汉字）
    #   版心残留   -> 下一行是长句正文，或该行前后都是长句
    def looks_verse(s):
        s = s.strip()
        if not s:
            return False
        if re.search(r'[，。？！：；、「」『』《》]', s):
            return False
        h = ''.join(c for c in s if '㐀' <= c <= '鿿')
        return 4 <= len(h) <= 9 and len(h) == len(s)

    seen_pos = {}
    keep = []
    removed = []
    for i, l in enumerate(lines):
        s = l.strip()
        m = RE_LINE.match(s)
        if m:
            n = cv(m.group(1))
            # 下一行是不是短联句？
            nxt = ''
            for j in range(i + 1, min(len(lines), i + 3)):
                if lines[j].strip():
                    nxt = lines[j].strip()
                    break
            prv = ''
            for j in range(i - 1, max(-1, i - 4), -1):
                if lines[j].strip():
                    prv = lines[j].strip()
                    break
            if not looks_verse(nxt):
                removed.append((i, n, prv[:26] + ' || ' + nxt[:26]))
                continue
        keep.append(l)
    lines = keep
    print("剔除版心残留的回目行 %d 处：" % len(removed))
    for i, n, c in removed:
        print("   line %d 第%d回  上下文: %s" % (i, n, c))

    # ---- B) 补整体缺失的回目
    # 卷首目次区（line ~21 起）：每回 2 行联句
    def is_verse(l):
        s = l.strip()
        if not s:
            return False
        if re.search(r'[，。？！：；、「」『』《》]', s):
            return False
        h = ''.join(c for c in s if '㐀' <= c <= '鿿')
        return 4 <= len(h) <= 9 and len(h) == len(s)

    toc_idx = [i for i in range(15, 90) if is_verse(lines[i])]
    toc_map = {}       # 首联前 3 字 -> (line_no, text)
    for i in toc_idx:
        s = lines[i].strip()
        h = ''.join(c for c in s if '㐀' <= c <= '鿿')
        toc_map.setdefault(h[:3], (i, s))
    print("目次联句 %d 条" % len(toc_map))

    have = set()
    for l in lines:
        m = RE_LINE.match(l.strip())
        if m:
            have.add(cv(m.group(1)))
    missing = [n for n in range(1, 33) if n not in have]
    print("仍缺回目：%s" % missing)

    # 缺回的首联（权威，来自《全文整理》）
    AUTH = {
        21: "吐幽情雙雙邃成美眷麗雨和",
        23: "參里母重邀雨澤佳人共返墨",
        28: "乞恩街薄兒愛蛭行毒計害主裁",
        14: "送行旌少霞別明往香士生",
        26: "語情筝夫婦言委婉善睡君",
        31: "善遇旋權充愛友奇作合暗易新",
    }
    inserts = []
    for n in missing:
        if n not in AUTH:
            continue
        # 用目次区里与权威首联最相似的联句做锚点
        best = None
        for k3, (ln, txt) in toc_map.items():
            s = set(''.join(c for c in txt if '㐀' <= c <= '鿿'))
            a = set(''.join(c for c in AUTH[n] if '㐀' <= c <= '鿿'))
            if not s or not a:
                continue
            r = len(s & a) / float(len(s | a))
            if best is None or r > best[0]:
                best = (r, ln, txt)
        if best is None or best[0] < 0.30:
            print("  第%d回 目次锚点不可靠（%.2f）" % (n, best[0] if best else 0))
            continue
        r, ln, txt = best
        # 在正文中找该联句首次出现的位置（回目应在该回开头）
        key = ''.join(c for c in txt if '㐀' <= c <= '鿿')[:3]
        cands = [i for i in range(toc_idx[-1] + 1, len(lines))
                 if key and key in ''.join(c for c in lines[i] if '㐀' <= c <= '鿿')]
        print("  第%d回 目次联句[%s] 相似=%.2f 正文候选=%s"
              % (n, txt[:12], r, cands[:3]))
        if cands:
            inserts.append((cands[0], n, txt))

    for ins, n, txt in sorted(inserts, reverse=True):
        lines.insert(ins, "第%s回" % cn2num(n))
        lines.insert(ins + 1, txt)
    if inserts:
        io.open(TXT, "w", encoding="utf-8").write('\n'.join(lines))
    print("补入 %d 个回目 -> %s" % (len(inserts), TXT))


if __name__ == "__main__":
    main()
