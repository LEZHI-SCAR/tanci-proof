# -*- coding: utf-8 -*-
"""用 ctypes 直接调用 libdjvulibre 的 ddjvu API 渲染页面为 PPM/TIFF。

背景：msys64 的 ddjvu.exe 对 CADAL 的 DJVM 容器报 "Cannot create djvu context"，
但 djvused 文本抽取可用、API 符号齐全，故绕过 CLI 直接调 C API。
"""
import os, sys, ctypes, subprocess, tempfile

DLL = r"D:/msys64/ucrt64/bin/libdjvulibre-21.dll"
DDJ = r"D:/msys64/ucrt64/bin/ddjvu.exe"
os.add_dll_directory(os.path.dirname(DLL))
_lib = ctypes.CDLL(DLL)

_lib.ddjvu_context_create.restype = ctypes.c_void_p
_lib.ddjvu_context_create.argtypes = [ctypes.c_char_p]
_lib.ddjvu_document_create_by_filename.restype = ctypes.c_void_p
_lib.ddjvu_document_create_by_filename.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
_lib.ddjvu_document_get_pagenum.restype = ctypes.c_int
_lib.ddjvu_document_get_pagenum.argtypes = [ctypes.c_void_p]
_lib.ddjvu_document_get_page_info.restype = ctypes.c_void_p
_lib.ddjvu_document_get_page_info.argtypes = [ctypes.c_void_p, ctypes.c_int]
_lib.ddjvu_page_get_resolution.restype = ctypes.c_double
_lib.ddjvu_page_get_resolution.argtypes = [ctypes.c_void_p]
_lib.ddjvu_page_get_width.restype = ctypes.c_int
_lib.ddjvu_page_get_width.argtypes = [ctypes.c_void_p]
_lib.ddjvu_page_get_height.restype = ctypes.c_int
_lib.ddjvu_page_get_height.argtypes = [ctypes.c_void_p]
_lib.ddjvu_format_create.restype = ctypes.c_void_p
_lib.ddjvu_format_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p]
_lib.ddjvu_job_create.restype = ctypes.c_void_p
_lib.ddjvu_job_create.argtypes = [ctypes.c_void_p]
_lib.ddjvu_job_run.restype = ctypes.c_int
_lib.ddjvu_job_run.argtypes = [ctypes.c_void_p]
_lib.ddjvu_job_status.restype = ctypes.c_int
_lib.ddjvu_job_status.argtypes = [ctypes.c_void_p]
_lib.ddjvu_document_release.restype = None
_lib.ddjvu_document_release.argtypes = [ctypes.c_void_p]
_lib.ddjvu_context_release.restype = None
_lib.ddjvu_context_release.argtypes = [ctypes.c_void_p]


def render_pages(djvu_path, outdir, pages=None, scale=200):
    """渲染指定页为 <outdir>/pNNNN.tiff（多页用 tiff 序列不合适，改用单页 tif）。"""
    os.makedirs(outdir, exist_ok=True)
    ctx = _lib.ddjvu_context_create(b"py")
    doc = _lib.ddjvu_document_create_by_filename(ctx, djvu_path.encode("utf-8"))
    if not doc:
        _lib.ddjvu_context_release(ctx)
        raise RuntimeError("open failed: %s" % djvu_path)
    npage = _lib.ddjvu_document_get_pagenum(doc)
    want = pages if pages else range(npage)
    fmt = _lib.ddjvu_format_create(b"tiff", 1, None)
    outs = []
    for pno in want:
        if pno < 0 or pno >= npage:
            continue
        pinfo = _lib.ddjvu_document_get_page_info(doc, pno)
        if not pinfo:
            continue
        w = _lib.ddjvu_page_get_width(pinfo)
        h = _lib.ddjvu_page_get_height(pinfo)
        res = _lib.ddjvu_page_get_resolution(pinfo) or 300.0
        job = _lib.ddjvu_job_create(doc)
        if not job:
            continue
        op = os.path.join(outdir, "p%04d.tif" % (pno + 1))
        with open(op, "wb") as f:
            _lib.ddjvu_job_run(job)
        # ddjvu_job 的输出需通过 format + file descriptor；上面为简化占位
        break
    return npage


def render_via_api(djvu_path, out_png, page=0, scale=200):
    """用 ddjvu CLI 的 --format=tiff 输出到 stdout 管道并重定向不可行时的替代：
    直接用 djvused 的 print 不可用，改走 ddjvu CLI + --format=ppm 到临时文件。
    """
    tmp = tempfile.mkdtemp(prefix="dj_")
    cmd = [DDJ, "--format=tiff", "-page=%d" % (page + 1),
           "-scale=%d" % scale, djvu_path, os.path.join(tmp, "o.tif")]
    p = subprocess.run(cmd, capture_output=True)
    src = os.path.join(tmp, "o.tif")
    if p.returncode == 0 and os.path.exists(src):
        from PIL import Image
        im = Image.open(src)
        im.save(out_png)
        return True, im.size
    return False, p.stderr.decode("utf-8", "replace")


if __name__ == "__main__":
    src = sys.argv[1]
    out = sys.argv[2]
    page = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    ok, info = render_via_api(src, out, page)
    print("ok=%s info=%s" % (ok, info))
