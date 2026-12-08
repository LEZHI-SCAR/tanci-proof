#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Assemble per-page OCR results into structured, formatted TXT files.

Outputs:
  1. 繡像筆生花-全文整理.txt   clean reading copy, chapter structure, no page markers
  2. 繡像筆生花-校对参照版.txt  same content + 〔页N〕 markers for proofreading
Prints a QA summary (chapters found, missing pages, char counts).
"""
import os, re, sys

WORK = r"D:\Program Files\WorkBuddy\bshtmp\pages"
OUTDIR = r"D:\文稿夹\新书"
N = 1319

# 6 个正文标题被 OCR 损毁的回目：{回号: (页码, 标题文字, 插入位置)}
# 标题文字均经原书页面图像目验校正；第三十回原书仅刻回次、无对句，故留空。
# 页 10/11 目录所载对句与此基本一致，可互为参照。
MANUAL_CHAPTERS = {
    12: (444, "悟玄機試挑女俠　省慈幃智逐頑徒　扶弱嫂重懲惡妾", "after"),
    13: (484, "無能婦信奸徒　樂道妻代求麗質", "after"),
    15: (558, "訴私胎防傷女操　捐老命端兒曹", "after"),
    18: (686, "建大義母女雙亡　聲孤忠兄弟仳力", "before"),
    28: (1084, "乞恩封薄兒愛婢　行毒計害主裁　人得凶音姊憐苦　安遠念夫代妻行", "after"),
    30: (1173, "", "after"),
}

def int2cn(n):
    digits = '零一二三四五六七八九'
    if n < 10:
        return digits[n]
    if n == 10:
        return '十'
    if n < 20:
        return '十' + digits[n % 10]
    s = digits[n // 10] + '十'
    if n % 10:
        s += digits[n % 10]
    return s

RE_HUI = re.compile(r"^第([0-9一二三四五六七八九十百零两]+)[回间聞]")
RE_CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")

CN = {'零': 0, '一': 1, '二': 2, '两': 2, '三': 3, '四': 4, '五': 5,
      '六': 6, '七': 7, '八': 8, '九': 9}

def cn2int(s):
    if s.isdigit():
        return int(s)
    if '十' in s:
        a, _, b = s.partition('十')
        hi = CN.get(a, 1) if a else 1
        lo = CN.get(b, 0) if b else 0
        return hi * 10 + lo
    return CN.get(s, -1)

def clean_line(l):
    l = l.replace('\u3000', ' ').strip()
    l = re.sub(r' {2,}', ' ', l)
    return l

def is_junk(l):
    return len(RE_CJK.findall(l)) < 2

def emit_manual(num, title, pno):
    """插入人工校正的回目标题（正文识别失败时以目验结果补齐）"""
    global in_body
    in_body = True
    chapters.append((num, pno))
    head = f"第{int2cn(num)}回"
    full = (head + "　" + title).strip()
    block = ["", "——" * 12, "", full]
    clean_body.extend(block)
    mark_body.extend(block[:3] + [full + f"　〔页{pno}〕"])


pages, missing = [], []
for i in range(1, N + 1):
    p = os.path.join(WORK, f"p{i:04d}.txt")
    if os.path.exists(p):
        with open(p, encoding='utf-8') as f:
            pages.append((i, f.read()))
    else:
        missing.append(i)

HEADER = (
    "繡像筆生花\n"
    "（清）邱心如 撰\n"
    "\n"
    "【整理说明】本稿由《繡像筆生花-邱心如.pdf》（1319页影印本，繁体竖排）\n"
    "经本地 OCR（RapidOCR / PP-OCRv4）逐页识别整理而成：\n"
    "· 竖排右起阅读顺序已按原书版式复原（上半页毕接下半页）；\n"
    "· 原书书眉、页码已剔除；弹词句读按栏内空隙切分；\n"
    "· 机器识别未经人工校对，异体字、形近字错误在所难免，引用前请核对影印原件。\n"
)

clean_body, mark_body = [], []
chapters = []          # (num, page)
in_body = False
fig_pages, toc_pages = [], []

for pno, text in pages:
    lines = [clean_line(l) for l in text.splitlines()]
    lines = [l for l in lines if l]
    if lines == ["[图版页]"]:
        fig_pages.append(pno)
        if not in_body:
            mark_body.append(f"〔卷首·页{pno}〕〔图版〕")
            clean_body.append("〔图版〕")
        continue
    n_hui = sum(1 for l in lines if RE_HUI.match(l))
    is_toc = n_hui >= 4
    if is_toc and not in_body:
        toc_pages.append(pno)
        mark_body.append(f"〔卷首·页{pno}〕")
        clean_body.append("〔目录〕")
        for l in lines:
            if not is_junk(l):
                clean_body.append(l)
                mark_body.append(l)
        continue
    # 人工校正回目（页首型：插在本页文字之前）
    for num, (mpage, mtitle, mpos) in MANUAL_CHAPTERS.items():
        if pno == mpage and mpos == "before":
            emit_manual(num, mtitle, pno)
    for l in lines:
        if is_junk(l):
            continue
        m = RE_HUI.match(l)
        if m and not is_toc:
            num = cn2int(m.group(1))
            rest = l[m.end():].strip()
            if not in_body:
                in_body = True
            chapters.append((num, pno))
            head = f"第{m.group(1)}回"
            block = ["", "——" * 12, "", (head + "　" + rest).strip()]
            clean_body.extend(block)
            mark_body.extend(block[:3] + [(head + "　" + rest).strip() + f"　〔页{pno}〕"])
            continue
        clean_body.append(l)
        mark_body.append(l if not in_body else l)
    # page marker at end of this page's block (body only)
    if in_body:
        mark_body.append(f"〔页{pno}〕")
    # 人工校正回目（页中/页尾型：插在本页文字之后）
    for num, (mpage, mtitle, mpos) in MANUAL_CHAPTERS.items():
        if pno == mpage and mpos == "after":
            emit_manual(num, mtitle, pno)

with open(os.path.join(OUTDIR, "繡像筆生花-全文整理.txt"), "w", encoding="utf-8") as f:
    f.write(HEADER + "\n" + "\n".join(clean_body) + "\n")
with open(os.path.join(OUTDIR, "繡像筆生花-校对参照版.txt"), "w", encoding="utf-8") as f:
    f.write(HEADER + "\n" + "\n".join(mark_body) + "\n")

# ---- QA summary ----
total_chars = sum(len(RE_CJK.findall(l)) for l in clean_body)
nums = [c[0] for c in chapters]
seq_ok = all(b == a + 1 for a, b in zip(nums, nums[1:]))
expected = set(range(1, 33))
found = set(nums)
print("=== QA SUMMARY ===")
print(f"pages processed: {len(pages)}/{N}  missing: {len(missing)}")
if missing:
    print("  missing pages:", missing[:30], "..." if len(missing) > 30 else "")
print(f"figure pages: {len(fig_pages)}  toc pages: {toc_pages}")
print(f"chapters detected: {len(chapters)}  sequence_ok: {seq_ok}")
if chapters:
    print("  first:", chapters[:3], " last:", chapters[-3:])
    print("  missing chapter numbers:", sorted(expected - found))
    dup = [n for n in found if nums.count(n) > 1]
    if dup: print("  duplicated chapter numbers:", sorted(set(dup)))
print(f"total CJK chars: {total_chars}")
