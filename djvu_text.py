# -*- coding: utf-8 -*-
import os
import config_paths as _cfg
import sys, re, subprocess

DJVUSED = _cfg.DJVUSED
OCT = set("01234567")

def extract_text(djvu_path):
    p = subprocess.run([DJVUSED, djvu_path, "-e", "output-all dummy"],
                       capture_output=True)
    # 输出是八进制转义的 ASCII：每个 \NNN 是一个 UTF-8 字节
    raw = p.stdout.decode("latin1", "replace")
    ba = bytearray()
    i, n = 0, len(raw)
    while i < n:
        if raw[i] == '\\' and i + 3 < n \
           and raw[i+1] in OCT and raw[i+2] in OCT and raw[i+3] in OCT:
            ba.append(int(raw[i+1:i+4], 8))
            i += 4
        else:
            ba.append(ord(raw[i]) & 0xFF)
            i += 1
    return ba.decode("utf-8", "replace")

PAGE_RE = re.compile(r'#\s*page\s+(\d+)')

def pages_with_keyword(txt, kw):
    res = []
    marks = [(int(m.group(1)), m.start()) for m in PAGE_RE.finditer(txt)]
    for idx, (num, start) in enumerate(marks):
        end = marks[idx+1][1] if idx+1 < len(marks) else len(txt)
        if kw in txt[start:end]:
            res.append(num)
    return res

if __name__ == "__main__":
    path = sys.argv[1]
    if len(sys.argv) > 2 and sys.argv[2] == "-show":
        txt = extract_text(path)
        print(txt[:1500])
    elif len(sys.argv) > 2:
        kw = sys.argv[2]
        txt = extract_text(path)
        print(f"keyword={kw!r} -> pages={pages_with_keyword(txt, kw)}")
    else:
        txt = extract_text(path)
        print("len=", len(txt), "含'回':", txt.count('回'), "含'第':", txt.count('第'))
