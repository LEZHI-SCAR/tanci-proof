# -*- coding: utf-8 -*-
"""DJVU (AT&TFORM:DJVM) IFF 解析与页面切分。

用途：msys64 的 djvulibre CLI 对 CADAL 的 DJVM 复合文档报
"Cannot create djvu context"（共享注释里的 XMLTags 块导致），
但单页 FORM:DJVU 文档可正常渲染。故按页切分，产出标准单页 DJVU 文件。

单页 DJVU 文件布局：
    "AT&T" + "FORM" + len + "DJVU" + chunks...
"""
import os, struct

AT_T = b"AT&T"


def _u32(d, o):
    return struct.unpack(">I", d[o:o + 4])[0]


def read_chunks(d, off, end):
    """在 [off,end) 区间内顺序读取 IFF chunk，返回 [(id, len, data_off, data_len)]。"""
    out = []
    while off + 8 <= end:
        cid = d[off:off + 4]
        ln = _u32(d, off + 4)
        out.append((cid, ln, off + 8, ln))
        off += 8 + ln + (ln & 1)
    return out


def parse_djvm(path):
    """解析 DJVM，返回 (info, [(page_index, byte_offset, byte_len), ...])。"""
    d = open(path, "rb").read()
    if d[:4] != AT_T or d[4:8] != b"FORM":
        raise ValueError("not an AT&TFORM file: %s" % path)
    form_len = _u32(d, 8)
    ftype = d[12:16]
    if ftype != b"DJVM":
        raise ValueError("not DJVM: %s" % ftype)
    pages = []
    for cid, ln, doff, dlen in read_chunks(d, 16, 12 + form_len):
        if cid == b"FORM" and d[doff:doff + 4] == b"DJVU":
            pages.append((len(pages), doff - 8, 8 + ln + (ln & 1)))
    return {"type": ftype, "size": len(d), "npages": len(pages)}, pages


def split_page(src, dst, index):
    """把第 index 页写为单页 DJVU 文件。"""
    d = open(src, "rb").read()
    form_len = _u32(d, 8)
    idx = 0
    off = 16
    while off + 8 <= 12 + form_len:
        cid = d[off:off + 4]
        ln = _u32(d, off + 4)
        if cid == b"FORM" and d[off + 8:off + 12] == b"DJVU":
            if idx == index:
                body = d[off + 8:off + 8 + ln]
                with open(dst, "wb") as f:
                    f.write(AT_T)
                    f.write(b"FORM")
                    f.write(struct.pack(">I", ln))
                    f.write(body)
                return True
            idx += 1
        off += 8 + ln + (ln & 1)
    return False


def split_all(src, outdir, limit=None):
    os.makedirs(outdir, exist_ok=True)
    info, pages = parse_djvm(src)
    n = len(pages) if limit is None else min(limit, len(pages))
    paths = []
    for i in range(n):
        p = os.path.join(outdir, "p%04d.djvu" % (i + 1))
        split_page(src, p, i)
        paths.append(p)
    return info, paths


if __name__ == "__main__":
    import sys
    src = sys.argv[1]
    outdir = sys.argv[2]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
    info, paths = split_all(src, outdir, limit)
    print("pages=%d out=%d -> %s" % (info["npages"], len(paths), outdir))
