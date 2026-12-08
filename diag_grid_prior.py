# -*- coding: utf-8 -*-
"""验证「七字格律」先验在真实影印 OCR 文本上的成立程度。"""
import re, os, glob
from collections import Counter

HAN = re.compile(r'[\u3400-\u9fff]')

def stats(lines, label, total=None):
    lens = []
    for l in lines:
        n = len(HAN.findall(l))
        if n > 0:
            lens.append(n)
    if not lens:
        return
    c = Counter(lens)
    m7 = sum(n for l, n in c.items() if l % 7 == 0)
    exact7 = c.get(7, 0)
    mult = sum(n for l, n in c.items() if l % 7 == 0 and l >= 7)
    print('%-30s 行=%-8d  长度为7倍数的行=%-8d(%5.1f%%)  恰为7字行=%-7d(%5.1f%%)  >=7且7倍数=%5.1f%%'
          % (label, len(lens), m7, 100.0*m7/len(lens), exact7, 100.0*exact7/len(lens),
             100.0*mult/len(lens)))
    print('%-30s 长度分布 top10: %s' % ('', ', '.join('%d:%d' % (k, v) for k, v in c.most_common(10))))

def from_txt(p, label, strip_page_marker=True):
    t = open(p, encoding='utf-8', errors='replace').read()
    lines = t.split('\n')
    if strip_page_marker:
        lines = [l for l in lines if not re.match(r'^=+\s*第', l.strip())]
    return stats([l for l in lines], label)

print('=' * 108)
print('【一】榴花梦·誊印影印本 OCR（竖列）—— 真实输入域')
d = r'D:\文稿夹\新书\榴花梦-李桂玉\誊印全本'
fs = sorted(glob.glob(os.path.join(d, '*.txt')))
print('   册数', len(fs))
for f in fs[:3]:
    from_txt(f, os.path.basename(f)[:28])

print()
print('【二】榴花梦·1998 影印排印本 OCR（横排行）')
d2 = r'D:\文稿夹\新书\榴花梦（1998版全十册）'
for f in sorted(glob.glob(os.path.join(d2, '*.txt')))[:3]:
    from_txt(f, os.path.basename(f)[:28])

print()
print('【三】其他弹词/宝卷影印 OCR（真实繁体输入域）')
for d3, tag in [(r'D:\文稿夹\新书\精忠傳彈詞', '精忠傳彈詞'),
                 (r'D:\文稿夹\新书\鳳凰山', '鳳凰山'),
                 (r'D:\文稿夹\新书\來生福彈詞', '來生福彈詞'),
                 (r'D:\文稿夹\新书\娛萱草彈詞', '娛萱草彈詞'),
                 (r'D:\文稿夹\新书\再生緣全傳_CADAL_IA', '再生緣CADAL'),
                 (r'D:\文稿夹\新书\再生緣_NLC892_抄本', '再生緣NLC892')]:
    fs = sorted(glob.glob(os.path.join(d3, '*.txt')))
    if not fs:
        continue
    for f in fs[:2]:
        from_txt(f, tag + ' ' + os.path.basename(f)[-12:])

print()
print('【四】笔生花·识典古籍OCR（横排行）')
for f in sorted(glob.glob(r'D:\文稿夹\新书\繡像筆生花-邱心如\0*_识典*.txt')):
    from_txt(f, os.path.basename(f)[:28])

print()
print('【五】对照：榴花梦晋江版（标签源，已知 28字=4韵句）')
from_txt(r'D:\文稿夹\新书\榴花梦晋江版\003_第一卷.txt', '003_第一卷.txt')
