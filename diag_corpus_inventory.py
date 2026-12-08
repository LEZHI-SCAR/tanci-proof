# -*- coding: utf-8 -*-
"""全局语料盘点：汉字量 / 繁体占比 / 标点密度 / 弹词韵文比 —— 为选训练材料提供统一口径。"""
import re, os, glob, sys
import opencc
from collections import Counter

cc = opencc.OpenCC('t2s')
HAN = re.compile(r'[\u3400-\u9fff]')
# 只统计「有实义的中文标点」
PUNCT = '，。；：？！、'
NEW = r'D:\文稿夹\新书'
SKIP_DIR = ('誊印全本', '誊印全本_正序', '榴花梦（1998版全十册）')

def scan_file(p, label, maxbytes=None):
    try:
        if p.lower().endswith('.epub'):
            import zipfile, html
            z = zipfile.ZipFile(p)
            names = [n for n in z.namelist() if n.endswith(('.xhtml', '.html', '.htm'))]
            txt = []
            for n in names:
                try:
                    h = z.read(n).decode('utf-8', 'replace')
                except Exception:
                    continue
                h = re.sub(r'<[^>]+>', '', h)
                txt.append(html.unescape(h))
            t = '\n'.join(txt)
        else:
            t = open(p, encoding='utf-8', errors='replace').read()
    except Exception as e:
        return None
    if maxbytes and len(t) > maxbytes:
        t = t[:maxbytes]
    han = HAN.findall(t)
    if len(han) < 3000:
        return None
    # 繁体占比：t2s 会变化的字
    cnt = Counter(han)
    trad = sum(n for ch, n in cnt.items() if cc.convert(ch) != ch)
    # 标点密度：每千字标点数
    npunct = sum(t.count(c) for c in PUNCT)
    # 韵文比：7 字句占比（按标点切句）
    segs = [s for s in re.split(r'[，。；：？！\n]', t) if s.strip()]
    lens = Counter(len(HAN.findall(s)) for s in segs)
    n7 = lens.get(7, 0)
    verse = 100.0 * n7 / max(len(segs), 1)
    return dict(label=label, han=len(han), tradpct=100.0*trad/len(han),
                pdens=1000.0*npunct/len(han), verse=verse, segs=len(segs))

rows = []
# 1) 顶层与一层的 txt / epub
for p in sorted(glob.glob(os.path.join(NEW, '*'))):
    if os.path.isdir(p):
        continue
    if p.lower().endswith(('.txt', '.epub')):
        r = scan_file(p, os.path.basename(p)[:38])
        if r: rows.append(r)
# 2) 一层子目录内的 txt（排除逐页大目录）
for d in sorted(glob.glob(os.path.join(NEW, '*'))):
    if not os.path.isdir(d):
        continue
    b = os.path.basename(d)
    if b in SKIP_DIR:
        continue
    for p in sorted(glob.glob(os.path.join(d, '*.txt'))):
        if os.path.basename(p).startswith(('01_RapidOCRver', '02_RapidOCRver')) and len(glob.glob(os.path.join(d,'*.txt'))) > 12:
            continue
        r = scan_file(p, b[:16]+'/'+os.path.basename(p)[:20], maxbytes=20_000_000)
        if r: rows.append(r)

rows.sort(key=lambda r: -r['han'])
print('%-46s %9s %8s %9s %8s' % ('语料', '汉字数', '繁体%', '标点/千字', '7字句%'))
print('-' * 90)
for r in rows:
    print('%-46s %9d %7.2f%% %9.1f %7.1f%%'
          % (r['label'], r['han'], r['tradpct'], r['pdens'], r['verse']))
