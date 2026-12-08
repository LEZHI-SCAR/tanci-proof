# -*- coding: utf-8 -*-
"""可行性探针：再生缘三版本的文本结构与可对齐性。"""
import re, os, glob, sys
from collections import Counter

HAN = re.compile(r'[\u3400-\u9fff]')
PUNCT = '，。；：？！、'

def load(p):
    return open(p, encoding='utf-8', errors='replace').read()

def profile(text, label, show=0):
    lines = [l for l in text.split('\n') if l.strip()]
    han = HAN.findall(text)
    # 句长分布（按标点切）
    segs = [s for s in re.split(r'[，。；：？！\n]', text) if s.strip()]
    lens = Counter(len(HAN.findall(s)) for s in segs)
    n7 = lens.get(7, 0)
    print('--- %s ---' % label)
    print('    汉字=%d  非空行=%d  句数=%d  7字句=%d (%.1f%%)'
          % (len(han), len(lines), len(segs), n7, 100.0*n7/max(len(segs),1)))
    print('    句长分布 top8: %s' % ', '.join('%d字:%d' % (k, v) for k, v in lens.most_common(8)))
    if show:
        for l in lines[:show]:
            print('      | %s' % l[:60])
    return text, lines, segs

print('=' * 100)
print('【再生缘·陈端生本】(简体·有标点·整理本)')
p_chen = r'D:\文稿夹\新书\再生缘-陈端生.txt'
t_chen, l_chen, s_chen = profile(load(p_chen), '陈端生本', show=8)

print()
print('【再生缘·NLC892 抄本】(影印 OCR)')
nlc = sorted(glob.glob(r'D:\文稿夹\新书\再生緣_NLC892_抄本\*.txt'))
t_nlc, l_nlc, s_nlc = profile(load(nlc[0]), 'NLC892 ' + os.path.basename(nlc[0]), show=8)

print()
print('【再生缘·CADAL 全传】(影印 OCR)')
cadal = sorted(glob.glob(r'D:\文稿夹\新书\再生緣全傳_CADAL_IA\*.txt'))
t_cad, l_cad, s_cad = profile(load(cadal[0]), 'CADAL ' + os.path.basename(cadal[0]), show=8)

print()
print('=' * 100)
print('【交叉验证可行性：首尾内容比对】')
print('陈端生本 首5行:')
for l in l_chen[:5]: print('   ', l[:70])
print('陈端生本 末5行:')
for l in l_chen[-5:]: print('   ', l[:70])
print()
print('NLC892 卷1 首5行:')
for l in l_nlc[:5]: print('   ', l[:70])
print('CADAL(一) 首5行:')
for l in l_cad[:5]: print('   ', l[:70])

print()
print('【关键：三源是否存在共有句】(用陈端生本的 12 字窗口在各源中检索)')
def ngrams(t, n=12):
    hs = HAN.findall(t)
    return [''.join(hs[i:i+n]) for i in range(0, len(hs)-n, n)]
g = ngrams(t_chen, 12)
nh = set(ngrams(t_nlc, 12))
ch = set(ngrams(t_cad, 12))
hit_n = sum(1 for x in g if x in nh)
hit_c = sum(1 for x in g if x in ch)
print('陈端生本 12字窗口 %d 个 -> 命中 NLC892 %d (%.1f%%) / CADAL %d (%.1f%%)'
      % (len(g), hit_n, 100.0*hit_n/max(len(g),1), hit_c, 100.0*hit_c/max(len(g),1)))
