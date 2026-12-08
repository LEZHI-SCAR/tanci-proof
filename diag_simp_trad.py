# -*- coding: utf-8 -*-
"""用 OpenCC 实测各文本的简繁构成（逐字符 t2s，若变化则判为繁体形）。"""
import re, os, sys, zipfile, glob
import opencc

cc = opencc.OpenCC('t2s')
HAN = re.compile(r'[\u3400-\u9fff]')

def analyze(text, label):
    han = HAN.findall(text)
    if not han:
        print('%-30s 空' % label); return
    trad = 0
    from collections import Counter
    c = Counter(han)
    for ch, n in c.items():
        if cc.convert(ch) != ch:
            trad += n
    simp = len(han) - trad
    # 繁简混排度：多少字同时含两种形态
    mixed = sum(1 for ch in c if cc.convert(ch) != ch and cc.convert(cc.convert(ch)) != ch)
    print('%-32s 字数=%-8d 简=%-8d 繁=%-8d 繁体占比=%5.2f%%  异体/繁简并存字种=%d'
          % (label, len(han), simp, trad, 100.0 * trad / len(han), mixed))
    return trad / len(han)

def from_txt(p, label=None):
    t = open(p, encoding='utf-8', errors='replace').read()
    return analyze(t, label or os.path.basename(p)[:30])

def from_docx(p, label=None):
    z = zipfile.ZipFile(p); x = z.read('word/document.xml').decode('utf-8')
    t = ''.join(re.findall(r'<w:t[^>]*>([^<]*)</w:t>', x))
    return analyze(t, label or os.path.basename(p)[:30])

if __name__ == '__main__':
    print('=' * 100)
    print('【笔生花】')
    d = r'D:\文稿夹\新书\繡像筆生花-邱心如'
    for f in sorted(glob.glob(os.path.join(d, '*.txt'))):
        if os.path.getsize(f) == 0: continue
        from_txt(f, os.path.basename(f)[:32])
    for f in glob.glob(os.path.join(d, '*.docx')):
        from_docx(f, '人工精校版-第七回')
    print()
    print('【榴花梦】')
    for f in [r'D:\文稿夹\新书\榴花梦-李桂玉\榴花梦-機械校對版.txt',
              r'D:\文稿夹\新书\榴花梦晋江版\01_RapidOCRver_榴花梦晋江版_全文.txt',
              r'D:\文稿夹\新书\榴花梦（1998版全十册）\01_RapidOCRver_榴花梦1998版_第1册.txt']:
        if os.path.exists(f): from_txt(f, os.path.basename(f)[:32])
    print()
    print('【再生缘】')
    from_txt(r'D:\文稿夹\新书\再生缘-陈端生.txt', '再生缘-陈端生')
    for f in glob.glob(r'D:\文稿夹\新书\再生緣_NLC892_抄本\*.txt'):
        from_txt(f, os.path.basename(f)[:32])
    for f in glob.glob(r'D:\文稿夹\新书\再生緣全傳_CADAL_IA\*.txt'):
        from_txt(f, os.path.basename(f)[:32])
