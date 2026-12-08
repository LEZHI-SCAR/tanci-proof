# -*- coding: utf-8 -*-
"""极简 PE 导出/导入表解析，用于诊断 DLL 依赖与导出符号。"""
import struct, sys


def _u16(d, o):
    return struct.unpack_from("<H", d, o)[0]


def _u32(d, o):
    return struct.unpack_from("<I", d, o)[0]


def sections(d):
    pe = _u32(d, 0x3C)
    nsec = _u16(d, pe + 6)
    optsz = _u16(d, pe + 20)
    base = pe + 24 + optsz
    out = []
    for i in range(nsec):
        o = base + i * 40
        name = d[o:o + 8].rstrip(b"\x00").decode("latin1")
        vsize, vaddr, rsize, raddr = struct.unpack_from("<IIII", d, o + 8)
        out.append((name, vaddr, vsize, raddr, rsize))
    return out, pe


def rva2off(secs, rva):
    for name, va, vs, ra, rs in secs:
        if va <= rva < va + max(vs, rs):
            return ra + (rva - va)
    return None


def exports(path):
    d = open(path, "rb").read()
    secs, pe = sections(d)
    opt = pe + 24
    magic = _u16(d, opt)
    dd = opt + (112 if magic == 0x20B else 96)
    exp_rva = _u32(d, dd)
    if not exp_rva:
        return []
    eo = rva2off(secs, exp_rva)
    nfun = _u32(d, eo + 20)
    nnam = _u32(d, eo + 24)
    afun = _u32(d, eo + 28)
    anam = _u32(d, eo + 32)
    aord = _u32(d, eo + 36)
    name_rva = _u32(d, eo + 12)
    dllname = d[rva2off(secs, name_rva):].split(b"\x00")[0].decode("latin1")
    noff = rva2off(secs, anam)
    names = []
    for i in range(nnam):
        r = _u32(d, noff + i * 4)
        off = rva2off(secs, r)
        names.append(d[off:].split(b"\x00")[0].decode("latin1"))
    return dllname, names


def imports(path):
    d = open(path, "rb").read()
    secs, pe = sections(d)
    opt = pe + 24
    magic = _u16(d, opt)
    dd = opt + (112 if magic == 0x20B else 96)
    imp_rva = _u32(d, dd + 8)
    out = []
    if not imp_rva:
        return out
    io = rva2off(secs, imp_rva)
    while True:
        oft, ts, fch, nm, ft = struct.unpack_from("<IIIII", d, io)
        if not nm:
            break
        no = rva2off(secs, nm)
        out.append(d[no:].split(b"\x00")[0].decode("latin1"))
        io += 20
    return out


if __name__ == "__main__":
    mode = sys.argv[1]
    path = sys.argv[2]
    if mode == "exp":
        dllname, names = exports(path)
        print("dll:", dllname, "exports:", len(names))
        pref = sys.argv[3] if len(sys.argv) > 3 else ""
        for n in names:
            if not pref or n.startswith(pref):
                print("  ", n)
    else:
        print("imports:")
        for n in imports(path):
            print("  ", n)
