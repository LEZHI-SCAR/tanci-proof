# -*- coding: utf-8 -*-
"""量化：句级简繁混排 + 各书独立版本清点。"""
import re, os, glob, zipfile
import opencc
from collections import Counter

cc = opencc.OpenCC('t2s')
HAN = re.compile(r'[\u3400-\u9fff]')
HANCH = set(chr(c) for c in range(0x3400,0x9fff+1))
PUNCT = '，。、；：？！「」『』《》…—～()（）'

def is_trad(ch):
    return cc.convert(ch) != ch

def script_mix(text, label, seg_split=None):
    """按句（标点/换行切）统计：同一句内同时出现简体形与繁体形的比例。"""
    han = [c for c in text if c in HANCH]
    # 逐字标注
    flags = [is_trad(c) for c in han]
    # 切句：原文标点+换行
    if seg_split is None:
        segs, cur = [], []
        for c in text:
            if c in PUNCT or c == '\n':
                if cur: segs.append(''.join(cur)); cur = []
            elif c in HANCH:
                cur.append(c)
        if cur: segs.append(''.join(cur))
    else:
        segs = seg_split(text)
    segs = [s for s in segs if s]
    n_mix = 0
    n_trad_only = 0
    n_simp_only = 0
    for s in segs:
        f = [is_trad(c) for c in s]
        if any(f) and not all(f):
            n_mix += 1
        elif all(f) and f:
            n_trad_only += 1
        else:
            n_simp_only += 1
    tot = len(segs)
    print('%-26s 句数=%-7d 混排句=%-6d(%5.2f%%)  全繁=%-6d(%5.1f%%)  全简=%-6d(%5.1f%%)'
          % (label, tot, n_mix, 100.0*n_mix/max(tot,1), n_trad_only,
             100.0*n_trad_only/max(tot,1), n_simp_only, 100.0*n_simp_only/max(tot,1)))
    # 混排样例
    shown = 0
    for s in segs:
        f = [is_trad(c) for c in s]
        if any(f) and not all(f) and shown < 5:
            print('      混排例: %s' % s[:30])
            shown += 1

def txt(p):
    return open(p, encoding='utf-8', errors='replace').read()

def docx_text(p):
    z = zipfile.ZipFile(p); x = z.read('word/document.xml').decode('utf-8')
    t = ''.join(re.findall(r'<w:t[^>]*>([^<]*)</w:t>', x))
    return t.replace('</w:p>', '\n')

print('=' * 100)
print('【A. 笔生花·人工精校版（第七回）句级简繁混排】')
p = r'D:\文稿夹\新书\繡像筆生花-邱心如\人工精校版-笔生花-第七回 薄幸郎草堂合卺 贞烈女旅馆投缳.docx'
t = docx_text(p)
script_mix(t, '精校版(第七回)')

print()
print('【B. 笔生花·机械校对版 句级混排】')
p2 = r'D:\文稿夹\新书\繡像筆生花-邱心如\繡像筆生花-機械校對版.txt'
script_mix(txt(p2), '機械校對版(全书)', seg_split=lambda s: [x for x in re.split(r'[，。；：？！\n]', s) if x])

print()
print('【C. 榴花梦·机械校对版 句级混排】')
p3 = r'D:\文稿夹\新书\榴花梦-李桂玉\榴花梦-機械校對版.txt'
script_mix(txt(p3), '榴花梦機械校對版', seg_split=lambda s: [x for x in re.split(r'[，。；：？！\n]', s) if x])

print()
print('【D. 再生缘·陈端生本 句级混排】')
p4 = r'D:\文稿夹\新书\再生缘-陈端生.txt'
script_mix(txt(p4), '再生缘-陈端生', seg_split=lambda s: [x for x in re.split(r'[，。；：？！\n]', s) if x])

print()
print('=' * 100)
print('【E. 独立版本清点】')
def cnt(d, pat):
    return len(glob.glob(os.path.join(d, pat)))
print('笔生花  识典OCR卷: %d   RapidOCR本: %d   人工精校docx: %d'
      % (cnt(r'D:\文稿夹\新书\繡像筆生花-邱心如', '0*_识典*.txt'),
         cnt(r'D:\文稿夹\新书\繡像筆生花-邱心如', '*RapidOCR*.txt'),
         cnt(r'D:\文稿夹\新书\繡像筆生花-邱心如', '*.docx')))
nlc = glob.glob(r'D:\文稿夹\新书\再生緣_NLC892_抄本\*.txt')
cadal = glob.glob(r'D:\文稿夹\新书\再生緣全傳_CADAL_IA\*.txt')
print('再生缘  NLC892抄本卷: %d (合计 %d 字)   CADAL全传册: %d (合计 %d 字)   陈端生本: 1'
      % (len(nlc), sum(len(HAN.findall(open(f,encoding='utf-8',errors='replace').read())) for f in nlc),
         len(cadal), sum(len(HAN.findall(open(f,encoding='utf-8',errors='replace').read())) for f in cadal)))
print('榴花梦  誊印影印本: 186册/29995页   1998排印本: 10册   晋江网文版: 1')
