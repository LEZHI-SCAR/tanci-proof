# -*- coding: utf-8 -*-
"""通过 ctypes 直接调用 libdjvulibre 的 ddjvu API 渲染 DJVU 页为 PNM/PNG。

动机
----
msys64 的 ddjvu.exe 在本机报 "Cannot create djvu context"（对任意文件，包括
不存在的文件都一样），说明是 CLI 自身在当前环境下初始化消息线程失败，
而非文件问题。而 djvused 的文本抽取路径可用，说明库本身能加载。
故绕过 CLI，直接调用 C API。

API 序列
--------
  ctx  = ddjvu_context_create(name)
  doc  = ddjvu_document_create_by_filename(ctx, path)
  n    = ddjvu_document_get_pagenum(doc)
  pinfo= ddjvu_document_get_pageinfo(doc, i)      # 3.5.30 起为 _imp 版本
  fmt  = ddjvu_format_create(b"pnm", 1, NULL)
  job  = ddjvu_document_job(doc)
  ddjvu_job_set_user_data(job, &fd)               # 需要 fd 形式，见下
  ddjvu_job_run(job)
  ddjvu_job_status(job)
"""
import os, ctypes, sys

DLL_UC = r"D:/msys64/ucrt64/bin/libdjvulibre-21.dll"
DLL_MW = r"D:/msys64/mingw64/bin/libdjvulibre-21.dll"

_lib = None


def load(dll=DLL_UC):
    global _lib
    if _lib is not None:
        return _lib
    os.add_dll_directory(os.path.dirname(dll))
    lib = ctypes.CDLL(dll)
    P = ctypes.c_void_p
    lib.ddjvu_context_create.restype = P
    lib.ddjvu_context_create.argtypes = [ctypes.c_char_p]
    lib.ddjvu_context_release.restype = None
    lib.ddjvu_context_release.argtypes = [P]
    lib.ddjvu_document_create_by_filename.restype = P
    lib.ddjvu_document_create_by_filename.argtypes = [P, ctypes.c_char_p]
    lib.ddjvu_document_get_pagenum.restype = ctypes.c_int
    lib.ddjvu_document_get_pagenum.argtypes = [P]
    lib.ddjvu_document_get_pageinfo.restype = P
    lib.ddjvu_document_get_pageinfo.argtypes = [P, ctypes.c_int]
    lib.ddjvu_document_get_pageinfo_imp.restype = P
    lib.ddjvu_document_get_pageinfo_imp.argtypes = [P, ctypes.c_int]
    lib.ddjvu_page_get_width.restype = ctypes.c_int
    lib.ddjvu_page_get_width.argtypes = [P]
    lib.ddjvu_page_get_height.restype = ctypes.c_int
    lib.ddjvu_page_get_height.argtypes = [P]
    lib.ddjvu_page_get_resolution.restype = ctypes.c_double
    lib.ddjvu_page_get_resolution.argtypes = [P]
    lib.ddjvu_format_create.restype = P
    lib.ddjvu_format_create.argtypes = [ctypes.c_char_p, ctypes.c_int, P]
    lib.ddjvu_document_job.restype = P
    lib.ddjvu_document_job.argtypes = [P]
    lib.ddjvu_job_set_user_data.restype = None
    lib.ddjvu_job_set_user_data.argtypes = [P, P]
    lib.ddjvu_job_status.restype = ctypes.c_int
    lib.ddjvu_job_status.argtypes = [P]
    lib.ddjvu_job_release.restype = None
    lib.ddjvu_job_release.argtypes = [P]
    _lib = lib
    return lib


def _pageinfo(lib, doc, i):
    for fn in ("ddjvu_document_get_pageinfo", "ddjvu_document_get_pageinfo_imp"):
        try:
            f = getattr(lib, fn)
        except AttributeError:
            continue
        pi = f(doc, i)
        if pi:
            return pi
    return None


def render(doc, page, out_path, scale=200):
    """渲染单页为 PNM 文件（pnm 格式为 djvulibre 原生输出，附 pillow 可转 PNG）。"""
    lib = load()
    fmt = lib.ddjvu_format_create(b"pnm", 1, None)
    if not fmt:
        raise RuntimeError("ddjvu_format_create failed")
    job = lib.ddjvu_document_job(doc)
    if not job:
        raise RuntimeError("ddjvu_document_job failed")
    # ddjvu 输出通过 job 的 user_data 指向 FILE*；用 ctypes FILE* 不便，
    # 改为直接写内存：设置 format 为 "pnm" 并用 ddjvu_document_print。
    return job, fmt


def render_to_file(doc, page, out_path, scale=200):
    """用 ddjvu_document_print 输出到文件（C 标准 FILE*，用 libc fdopen 构造）。"""
    lib = load()
    msvcrt = ctypes.CDLL("msvcrt")
    fd = msvcrt._open(os.path.abspath(out_path).encode(), 0x110 | 0x4, 0o666)  # O_WRONLY|O_CREAT|O_TRUNC
    if fd < 0:
        raise RuntimeError("open failed")
    fmt = lib.ddjvu_format_create(b"pnm", 1, None)
    if not fmt:
        raise RuntimeError("format_create failed")
    # ddjvu_document_print(doc, format, page, output, filename)
    lib.ddjvu_document_print.restype = ctypes.c_int
    lib.ddjvu_document_print.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                         ctypes.c_int, ctypes.c_void_p,
                                         ctypes.c_char_p]
    rc = lib.ddjvu_document_print(doc, fmt, page, ctypes.c_void_p(fd),
                                   out_path.encode())
    msvcrt._close(fd)
    return rc


def page_info(path, page=0):
    lib = load()
    ctx = lib.ddjvu_context_create(b"py")
    doc = lib.ddjvu_document_create_by_filename(ctx, path.encode())
    if not doc:
        raise RuntimeError("doc create failed")
    n = lib.ddjvu_document_get_pagenum(doc)
    pi = _pageinfo(lib, doc, page)
    info = {"npages": n}
    if pi:
        info.update({"w": lib.ddjvu_page_get_width(pi),
                     "h": lib.ddjvu_page_get_height(pi),
                     "res": lib.ddjvu_page_get_resolution(pi)})
    return ctx, doc, info


if __name__ == "__main__":
    src = sys.argv[1]
    out = sys.argv[2]
    page = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    ctx, doc, info = page_info(src, page)
    print("info:", info)
    rc = render_to_file(doc, page, out)
    print("print rc:", rc, "size:", os.path.getsize(out) if os.path.exists(out) else -1)
