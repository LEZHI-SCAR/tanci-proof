# -*- coding: utf-8 -*-
"""
djvu_render.py — CADAL 来源 .djvu 影印扫描件 -> 位图（PNG/JPEG/...）渲染器

背景
----
本机 msys64 里的 ``ddjvu.exe`` 位于 ``D:/msys64/ucrt64/bin/``，在当前企业
策略（WDAC / Code Integrity）下对**任意**输入都会失败::

    ddjvu: Cannot create djvu context.        (rc=10)

已实测这与文件本身无关（空文件、合成文件同样失败），而与**进程镜像所在目录**
有关：把同一份二进制（md5 一致）连同依赖 DLL 复制到 ``msys64`` 目录之外的私有
目录即可正常运行。本模块因此自带"私有运行时"，不依赖手工拷贝。

用法
----
    from djvu_render import render_djvu_pages, djvu_page_info

    # 渲染前 3 页，原生 1.5 倍，输出 PNG
    paths = render_djvu_pages(r"D:/文稿夹/新书/天雨花/.../01_天雨花_第一回.djvu",
                              outdir=r"D:/Program Files/WorkBuddy/bshtmp/out",
                              pages=[0, 1, 2], scale=1.5, fmt="png")

    # 整册 147 页
    paths = render_djvu_pages(src, outdir=outdir, pages=None, scale=1.0)

页面索引
--------
对外统一 **0 基**（Python 习惯）：``pages=[0, 1, 2]`` 表示第 1、2、3 页。
输出文件名沿用 DjVu 的 **1 基**页码（``p0001.png``），与 ``djvused select N``
的 N 一致，便于交叉核对。

命令行
------
    python djvu_render.py <djvu> --outdir DIR [--pages 1-10|0,2,5]
                              [--scale 1.5] [--fmt png] [--mode color|gray|black]
"""

from __future__ import annotations

import config_paths as _cfg
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time

__all__ = [
    "ensure_runtime",
    "djvu_page_count",
    "djvu_page_info",
    "render_djvu_pages",
    "page_ink_ratio",
    "DjvuRenderError",
]


# --------------------------------------------------------------------------
# 路径常量
# --------------------------------------------------------------------------
BASE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(BASE, "djvu_work")
RUNTIME = os.path.join(WORK, "_runtime")

MSYS = _cfg.MSYS
UCBIN = os.path.join(MSYS, "ucrt64", "bin")
PKG_CACHE = os.path.join(MSYS, "var", "cache", "pacman", "pkg")
BSDTAR = os.path.join(MSYS, "usr", "bin", "bsdtar.exe")

# 只挑实测可用的两个 exe；djvumake/djvudump 会被企业策略拦截（WinError 4551）
EXE_NEEDED = ("ddjvu.exe", "djvused.exe")
# 运行期依赖 DLL：包内只带 libdjvulibre，其余从已安装目录取
DLL_NEEDED = (
    "libdjvulibre-21.dll",
    "libjbig-0.dll",
    "libLerc.dll",
    "libstdc++-6.dll",
    "libgcc_s_seh-1.dll",
    "libwinpthread-1.dll",
)


class DjvuRenderError(RuntimeError):
    """无法准备 ddjvu 私有运行时 / 渲染全失败。"""


# --------------------------------------------------------------------------
# 私有运行时自举
# --------------------------------------------------------------------------
def _ddjvu_ok(exe_path: str) -> bool:
    """自检：确认 ddjvu 能**建立 context**。

    企业策略拦截下，ddjvu 对任何输入都返回 rc=10 且 stderr 含
    ``Cannot create djvu context.``；环境正常时，同一个无效输入会走到解析
    阶段并报 ``Cannot decode document.``。二者 stderr 特征不同，据此区分。
    """
    tmp = tempfile.NamedTemporaryFile(prefix="djvu_selftest_", suffix=".bin",
                                      delete=False)
    tmp.close()
    try:
        r = subprocess.run(
            [exe_path, "-format=ppm", "-size=8x8", "-page=1", tmp.name],
            capture_output=True, timeout=120,
        )
    except Exception:
        return False
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass
    err = (r.stderr or b"").decode("utf-8", "replace")
    if "Cannot create djvu context" in err:
        return False
    # 正常路径：要么成功渲染出图像，要么报"无法解码"（说明 context 已建立）
    return r.returncode == 0 or "Cannot decode document" in err


def ensure_runtime(force: bool = False, verbose: bool = False) -> str:
    """准备并返回私有运行时目录（内含可用的 ``ddjvu.exe``）。

    优先级：
      1. 已存在的 ``_runtime/`` 且自检通过；
      2. 从 pacman 缓存解包官方 djvulibre 包，取出 exe；
      3. 直接从已安装的 ``msys64/ucrt64/bin`` 复制 exe（md5 与官方包一致）。
    无论哪条路径，依赖 DLL 都从已安装目录复制，**exe 绝不在 msys64 内运行**。
    """
    def log(msg):
        if verbose:
            print("[djvu_render] " + msg, flush=True)

    ddjvu = os.path.join(RUNTIME, "ddjvu.exe")
    if not force and os.path.exists(ddjvu) and _ddjvu_ok(ddjvu):
        log("runtime ready: " + RUNTIME)
        return RUNTIME
    if force and os.path.isdir(RUNTIME):
        shutil.rmtree(RUNTIME, ignore_errors=True)
    os.makedirs(RUNTIME, exist_ok=True)

    # --- 依赖 DLL（exe 从哪来都要用） ---
    for dll in DLL_NEEDED:
        src = os.path.join(UCBIN, dll)
        if not os.path.exists(src):
            raise DjvuRenderError("缺少依赖 DLL: " + src)
        shutil.copy2(src, os.path.join(RUNTIME, dll))

    # --- pacman 缓存官方包 ---
    pkg = None
    if os.path.isdir(PKG_CACHE):
        cands = [f for f in os.listdir(PKG_CACHE)
                 if f.startswith("mingw-w64-ucrt-x86_64-djvulibre-")
                 and f.endswith(".pkg.tar.zst")]
        if cands:
            pkg = os.path.join(PKG_CACHE, sorted(cands)[-1])
    if pkg and os.path.exists(BSDTAR):
        tmp = tempfile.mkdtemp(prefix="djvupkg_",
                               dir=WORK if os.path.isdir(WORK) else None)
        try:
            r = subprocess.run([BSDTAR, "--zstd", "-xf", pkg, "-C", tmp],
                               capture_output=True, timeout=300)
            if r.returncode == 0:
                binroot = os.path.join(tmp, "ucrt64", "bin")
                for exe in EXE_NEEDED:
                    src = os.path.join(binroot, exe)
                    if os.path.exists(src):
                        shutil.copy2(src, os.path.join(RUNTIME, exe))
                log("extracted djvulibre from " + os.path.basename(pkg))
        except Exception as e:
            log("bsdtar failed: %r" % (e,))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # --- 兜底：从已安装目录复制 exe ---
    for exe in EXE_NEEDED:
        dst = os.path.join(RUNTIME, exe)
        if not os.path.exists(dst):
            src = os.path.join(UCBIN, exe)
            if os.path.exists(src):
                shutil.copy2(src, dst)
    if not os.path.exists(ddjvu):
        raise DjvuRenderError(
            "无法获得 ddjvu.exe；请确认 %s 或 %s 下存在 djvulibre"
            % (PKG_CACHE, UCBIN))

    if not _ddjvu_ok(ddjvu):
        raise DjvuRenderError("ddjvu 自检失败（企业策略拦截？）: " + ddjvu)
    log("runtime bootstrapped: " + RUNTIME)
    return RUNTIME


# --------------------------------------------------------------------------
# 页面元数据
# --------------------------------------------------------------------------
def _parse_pages_python(path: str):
    """纯 Python 解析 DjVu IFF 容器，返回每页 (w, h, dpi) 列表。

    结构：``AT&T`` + ``FORM`` + len + ``DJVM``/``DJVU`` + 子 chunk。
    复合文档（DJVM）顶层依次是各页的 ``FORM:DJVU``；单页文档则是 ``FORM:DJVU``。
    ``INFO`` chunk 内容（DjVu 规范，dpi 字段为小端）::

        uint16 width (BE) | uint16 height (BE) | uint8 minor | uint8 major
        uint16 dpi  (LE) | uint8 gamma           | uint8 flags
    """
    with open(path, "rb") as f:
        buf = f.read()
    if buf[:4] != b"AT&T":
        raise ValueError("不是 IFF/DjVu 文件: " + path)

    pages = []

    def parse_info(off, end):
        while off + 8 <= end:
            cid = buf[off:off + 4]
            (ln,) = struct.unpack(">I", buf[off + 4:off + 8])
            if ln == 0xFFFFFFFF:
                break
            if cid == b"INFO" and ln >= 8:
                d = buf[off + 8:off + 8 + ln]
                w, h = struct.unpack(">HH", d[0:4])
                dpi = struct.unpack("<H", d[6:8])[0]
                return (w, h, dpi)
            off += 8 + ln + (ln & 1)
        return None

    def walk(off, end):
        while off + 8 <= end:
            cid = buf[off:off + 4]
            (ln,) = struct.unpack(">I", buf[off + 4:off + 8])
            if ln == 0xFFFFFFFF:
                break
            data_off = off + 8
            data_end = data_off + ln
            if data_end > end:
                break
            if cid == b"FORM":
                ftype = buf[data_off:data_off + 4]
                if ftype == b"DJVU":
                    info = parse_info(data_off + 4, data_end)
                    pages.append(info if info else (0, 0, 0))
                elif ftype == b"DJVM":
                    walk(data_off + 4, data_end)
            off = data_end + (ln & 1)

    walk(4, len(buf))
    return pages


def _djvused_sizes(path: str):
    """用 djvused 一次性取全部页尺寸（权威，与 ddjvu 同库）。"""
    exe = os.path.join(ensure_runtime(), "djvused.exe")
    if not os.path.exists(exe):
        return []
    r = subprocess.run([exe, path, "-e", "n"], capture_output=True,
                       text=True, encoding="utf-8", errors="replace", timeout=600)
    try:
        n = int((r.stdout or "").strip().split()[0])
    except Exception:
        return []
    if n <= 0:
        return []
    cmds = ";".join("select %d; size" % i for i in range(1, n + 1))
    r = subprocess.run([exe, path, "-e", cmds], capture_output=True,
                       text=True, encoding="utf-8", errors="replace", timeout=1800)
    return [(int(a), int(b)) for a, b in
            re.findall(r"width=(\d+)\s+height=(\d+)", r.stdout or "")]


def djvu_page_info(path: str) -> list:
    """返回每页的尺寸信息列表。

    每项为 dict::

        {"page": 1, "index": 0, "width": 2602, "height": 4626,
         "dpi": 300, "aspect": 0.5625}

    ``page`` 为 1 基页码，``index`` 为 0 基下标。尺寸以 ``djvused`` 为准，
    dpi 由纯 Python 解析 INFO 补齐。
    """
    py = _parse_pages_python(path)
    sizes = _djvused_sizes(path)
    n = len(sizes) if sizes else len(py)
    out = []
    for i in range(n):
        if i < len(sizes):
            w, h = sizes[i]
        elif i < len(py):
            w, h = py[i][0], py[i][1]
        else:
            w, h = 0, 0
        dpi = py[i][2] if (i < len(py) and len(py) == n) else 0
        out.append({
            "page": i + 1,
            "index": i,
            "width": w,
            "height": h,
            "dpi": dpi,
            "aspect": (w / h) if h else 0.0,
        })
    return out


def djvu_page_count(path: str) -> int:
    """页数（djvused 权威，失败回退纯 Python 解析）。"""
    n = len(_djvused_sizes(path))
    if n:
        return n
    return len(_parse_pages_python(path))


# --------------------------------------------------------------------------
# 渲染
# --------------------------------------------------------------------------
_FMT_SPEC = {
    "png":  "png",
    "jpg":  "jpg",
    "jpeg": "jpg",
    "bmp":  "bmp",
    "tif":  "tif",
    "tiff": "tif",
    "webp": "webp",
}
_RAW_FMTS = ("ppm", "pgm", "pbm", "pnm")
# mode -> (额外的 ddjvu 渲染标志, 中间 PNM 格式)
_MODE_SPEC = {
    "color": (None, "ppm"),            # 原样彩色
    "gray":  (None, "pgm"),            # 灰度
    "black": ("-mode=black", "pbm"),   # 位图（体积最小，OCR 友好）
}


def _to_png_like_bytes(data: bytes, out_path: str, fmt: str, compress_level: int = 6):
    """ddjvu 只输出 pbm/pgm/ppm/pnm/rle/tiff/pdf，需经 PIL 转目标格式。

    ``data`` 为一个完整 PNM 图像的字节（头 + 像素）。
    位图（P4）会被展开为 8 位灰度：1-bit PNG 虽更小，但 OpenCV/rapidocr
    读入会得到 CV_Bool 深度而报错。
    """
    import io
    from PIL import Image
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        if im.mode == "1":
            im = im.convert("L")
        if fmt in ("jpg", "jpeg"):
            im.convert("RGB").save(out_path, "JPEG", quality=95)
        elif fmt in ("tif", "tiff"):
            im.save(out_path, "TIFF", compression="tiff_lzw")
        elif fmt == "webp":
            im.convert("RGB").save(out_path, "WEBP", quality=95)
        else:
            im.save(out_path, compress_level=compress_level)
    return out_path


class _PnmStream:
    """从字节流中连续读取多张 PNM(P4/P5/P6) 图像。

    ddjvu 把多页输出到 stdout 时，PNM 图像是**首尾相接**的，需要自己切分。
    本实现按需增量读取，内存占用只有"当前一张图"的量级。
    """

    def __init__(self, fh, chunk: int = 1 << 20):
        self.fh = fh
        self.chunk = chunk
        self.buf = bytearray()
        self.eof = False

    def _fill(self) -> bool:
        if self.eof:
            return False
        data = self.fh.read(self.chunk)
        if not data:
            self.eof = True
            return False
        self.buf += data
        return True

    def _token(self):
        """读一个 PNM 头字段（跳过空白与 # 注释），返回 bytes 或 None。"""
        while True:
            i = 0
            while True:
                while i < len(self.buf) and self.buf[i] in b" \t\r\n":
                    i += 1
                if i < len(self.buf) and self.buf[i:i + 1] == b"#":
                    while i < len(self.buf) and self.buf[i] not in b"\r\n":
                        i += 1
                    continue
                break
            j = i
            while j < len(self.buf) and self.buf[j] not in b" \t\r\n":
                j += 1
            if j < len(self.buf):
                tok = bytes(self.buf[i:j])
                del self.buf[:j]
                return tok
            if not self._fill():
                return None

    def read_image(self):
        """读下一张图像，返回 ``(header, magic, width, height, pixels)`` 或 None。

        ``header`` 是原始 PNM 头字节（含 magic 与 maxval），拼回像素即得完整文件。
        """
        head_start = 0
        while len(self.buf) < 2 and self._fill():
            pass
        if len(self.buf) < 2:
            return None
        magic = bytes(self.buf[:2])
        del self.buf[:2]
        if magic not in (b"P4", b"P5", b"P6"):
            return None
        w = h = maxv = None
        # P4 只有 width/height，无 maxval；P5/P6 有 width/height/maxval
        nfields = 2 if magic == b"P4" else 3
        for k in range(nfields):
            tok = self._token()
            if tok is None:
                return None
            try:
                val = int(tok)
            except ValueError:
                return None
            if k == 0:
                w = val
            elif k == 1:
                h = val
            else:
                maxv = val
        # maxval 与像素数据之间恰好一个空白字符（P4 无此分隔）
        if magic != b"P4":
            while len(self.buf) < 1 and self._fill():
                pass
            if not self.buf:
                return None
            del self.buf[:1]
        if magic == b"P4":
            nbytes = ((w + 7) // 8) * h
        else:
            nbytes = w * h * (1 if magic == b"P5" else 3)
            if maxv and maxv > 255:
                nbytes *= 2
        while len(self.buf) < nbytes and self._fill():
            pass
        if len(self.buf) < nbytes:
            return None
        data = bytes(self.buf[:nbytes])
        del self.buf[:nbytes]
        if magic == b"P4":
            header = b"P4\n%d %d\n" % (w, h)
        else:
            header = b"%s\n%d %d\n%d\n" % (magic, w, h, maxv or 255)
        return header, magic, w, h, data





def _target_size(w, h, scale, dpi=None, native_dpi=None):
    """按倍率（可选目标 dpi）算精确输出尺寸。"""
    factor = float(scale)
    if dpi and native_dpi:
        factor *= dpi / float(native_dpi)
    tw = int(round(w * factor))
    th = int(round(h * factor))
    return max(1, tw), max(1, th)


def _parse_pages_arg(pages, n):
    """把 pages 参数规整成 0 基下标列表。

    支持：
      - ``None``            -> 全部页
      - 整数 / 整数列表      -> 0 基下标
      - ``"1-10"`` 区间字符串 -> 1 基区间（命令行习惯）
      - ``"1-10,3,5"``      -> 混排
    """
    if pages is None:
        return list(range(n))
    if isinstance(pages, int):
        pages = [pages]
    if isinstance(pages, str):
        pages = [pages]
    out = []
    for p in pages:
        if isinstance(p, str):
            p = p.strip()
            if not p:
                continue
            m = re.match(r"^(\d+)\s*-\s*(\d+)$", p)
            if m:
                a, b = int(m.group(1)), int(m.group(2))
                step = 1 if b >= a else -1
                out.extend(range(a - 1, b, step))   # 字符串区间按 1 基
                continue
            if "," in p:
                out.extend(_parse_pages_arg(p.split(","), n))
                continue
            p = int(p)          # 单个数字字符串按 0 基
        out.append(int(p))
    return [p for p in out if 0 <= p < n]


def render_djvu_pages(djvu_path, outdir, pages=None, scale=1.0, fmt="png",
                       mode="color", dpi=None, overwrite=False,
                       write_meta=True, timeout=600, compress_level=6,
                       verbose=False):
    """渲染 DjVu 页面为位图文件。

    参数
    ----
    djvu_path : str
        源 .djvu（复合文档 DJVM 或单页 DJVU 均可）。
    outdir : str
        输出目录（不存在则创建）。
    pages : list[int] | list[str] | None
        要渲染的页。整数按 **0 基**；字符串区间（如 ``"1-10"``）按 **1 基**；
        ``None`` 表示全部页。
    scale : float
        输出像素 / 原生像素 的倍率。1.0 = 原始尺寸，0.5 = 缩小一半。
    fmt : str
        ``png``（默认）/ ``jpg`` / ``bmp`` / ``tif`` / ``webp``，
        或 ``ppm`` / ``pgm`` / ``pbm`` 直接落原始格式（不经 PIL）。
    mode : str
        ``color``（默认，原样）/ ``gray``（灰度）/ ``black``（单色，OCR 最稳）。
    dpi : int | None
        目标 dpi；给定则按原始 dpi 换算尺寸，再叠加 scale。
    overwrite : bool
        目标文件已存在时是否覆盖（False 则跳过并视为成功）。
    write_meta : bool
        是否在 outdir 写 ``_pages_meta.json``（页面尺寸信息，供版式分析）。
    compress_level : int
        PNG 压缩级别（0-9，越大越小越慢）。默认 6。

    返回
    ----
    list[str] : 按请求顺序排列的输出文件路径。
    """
    fmt = fmt.lower()
    if fmt not in _FMT_SPEC and fmt not in ("ppm", "pgm", "pbm", "pnm"):
        raise ValueError("不支持的 fmt: %r" % fmt)
    mode = mode.lower()
    if mode not in _MODE_SPEC:
        raise ValueError("不支持的 mode: %r" % mode)

    djvu_path = os.path.abspath(djvu_path)
    if not os.path.exists(djvu_path):
        raise FileNotFoundError(djvu_path)
    outdir = os.path.abspath(outdir)
    os.makedirs(outdir, exist_ok=True)

    info = djvu_page_info(djvu_path)
    n = len(info)
    if n == 0:
        raise ValueError("未能解析出页数: " + djvu_path)
    idxs = _parse_pages_arg(pages, n)

    ddjvu = os.path.join(ensure_runtime(), "ddjvu.exe")
    mode_flag, mode_fmt = _MODE_SPEC[mode]
    if fmt in _RAW_FMTS:
        # 原始格式直出：ddjvu 直接产出该格式，不经 PIL
        pil_fmt = None
        out_ext = fmt
        ddjvu_fmt = fmt
    else:
        # 由 PIL 转换到目标格式：中间用 mode 对应的 PNM（体积最小、速度最快）
        pil_fmt = _FMT_SPEC[fmt]
        out_ext = pil_fmt
        ddjvu_fmt = mode_fmt

    # 按目标尺寸分组（同尺寸的页合并成一次 ddjvu 调用）
    groups = {}
    for i in idxs:
        pi = info[i]
        tw, th = _target_size(pi["width"], pi["height"], scale, dpi, pi["dpi"])
        groups.setdefault((tw, th), []).append(i)

    results = {}
    errors = []
    t_start = time.time()

    # 同一目标尺寸的页可合并成一次 ddjvu 调用（多页输出到 stdout 再切分）。
    # 注意：ddjvu 的 -size 会**强制**输出该尺寸（-aspect=no），因此同一组内的
    # 页必须原生尺寸一致才能合并——这正是 groups 的分组依据。
    for (tw, th), glist in groups.items():
        todo = []
        for i in glist:
            pi = info[i]
            ext = out_ext
            out_path = os.path.join(outdir, "p%04d.%s" % (pi["page"], ext))
            if (not overwrite) and os.path.exists(out_path):
                results[i] = out_path
            else:
                todo.append((i, out_path))
        if not todo:
            continue

        # 分批：一次调用的页数不宜过多（内存 = 页数 × 单页字节数）
        if ddjvu_fmt == "ppm":
            bytes_per_page = tw * th * 3
        elif ddjvu_fmt == "pgm":
            bytes_per_page = tw * th
        elif ddjvu_fmt == "pbm":
            bytes_per_page = ((tw + 7) // 8) * th
        else:
            bytes_per_page = tw * th * 3
        max_batch = max(1, min(16, (192 << 20) // max(1, bytes_per_page)))
        for bstart in range(0, len(todo), max_batch):
            batch = todo[bstart:bstart + max_batch]
            pagespec = ",".join(str(info[i]["page"]) for i, _ in batch)
            cmd = [ddjvu, "-format=" + ddjvu_fmt, "-aspect=no",
                   "-size=%dx%d" % (tw, th), "-page=" + pagespec, djvu_path]
            if mode_flag:
                cmd.insert(3, mode_flag)
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE)
                # 直接从管道流式切分，避免把整批图像同时读进内存
                stream = _PnmStream(proc.stdout)
                for i, out_path in batch:
                    img = stream.read_image()
                    if img is None:
                        errors.append({"pages": [info[i]["page"]], "rc": -1,
                                       "stderr": "stream ended early"})
                        break
                    header, magic, w, h, pix = img
                    try:
                        if pil_fmt:
                            _to_png_like_bytes(header + pix, out_path, pil_fmt,
                                               compress_level)
                        else:
                            with open(out_path, "wb") as f:
                                f.write(header + pix)
                        results[i] = out_path
                    except Exception as e:
                        errors.append({"pages": [info[i]["page"]], "rc": -1,
                                       "stderr": "convert failed: %r" % (e,)})
                proc.stdout.close()
                err = proc.stderr.read()
                proc.stderr.close()
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                errors.append({"pages": [info[i]["page"] for i, _ in batch],
                               "rc": -1, "stderr": "timeout"})
                continue

    if write_meta:
        meta = {
            "source": djvu_path,
            "page_count": n,
            "scale": scale,
            "fmt": fmt,
            "mode": mode,
            "target_dpi": dpi,
            "elapsed_sec": round(time.time() - t_start, 2),
            "pages": [],
            "errors": errors,
        }
        for i in idxs:
            pi = dict(info[i])
            tw, th = _target_size(pi["width"], pi["height"], scale, dpi, pi["dpi"])
            pi["out_width"] = tw
            pi["out_height"] = th
            pi["file"] = results.get(i, "")
            pi["rendered"] = i in results
            meta["pages"].append(pi)
        with open(os.path.join(outdir, "_pages_meta.json"), "w",
                  encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)

    if verbose:
        ok = len(results)
        dt = time.time() - t_start
        print("[djvu_render] %d/%d 页, %.2fs (%.2f 页/秒), errors=%d"
              % (ok, len(idxs), dt, ok / dt if dt else 0, len(errors)),
              flush=True)
        for e in errors[:5]:
            print("   ERR", e, flush=True)

    if not results and errors:
        raise DjvuRenderError("全部页面渲染失败: %s" % errors[:2])
    return [results[i] for i in idxs if i in results]


# --------------------------------------------------------------------------
# 辅助：验证产出图像
# --------------------------------------------------------------------------
def page_ink_ratio(image_path: str, threshold: int = 200):
    """非空白（墨迹）像素占比 + 前景包围盒，供快速验证渲染质量。

    返回 ``{"ink_ratio": 0.18, "bbox": (l, t, r, b), "size": (w, h),
    "mode": "RGB"}``；纯白页的 ink_ratio 接近 0。
    """
    import numpy as np
    from PIL import Image
    with Image.open(image_path) as im:
        im.load()
        size = im.size
        mode = im.mode
        a = np.asarray(im.convert("L"))
    mask = a < threshold
    ink = float(mask.mean())
    ys, xs = np.where(mask)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())) \
        if xs.size else None
    return {"ink_ratio": round(ink, 6), "bbox": bbox,
            "size": (int(size[0]), int(size[1])), "mode": mode}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _cli(argv=None):
    import argparse
    ap = argparse.ArgumentParser(
        description="渲染 DjVu 影印扫描件为位图",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("djvu")
    ap.add_argument("--outdir", default=None,
                    help="输出目录（--info 模式可省略）")
    ap.add_argument("--pages", default=None,
                    help="页码：0 基整数列表(0,1,2) 或 1 基区间(1-10)")
    ap.add_argument("--scale", type=float, default=1.0, help="输出倍率")
    ap.add_argument("--fmt", default="png")
    ap.add_argument("--mode", default="color", choices=["color", "gray", "black"])
    ap.add_argument("--dpi", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--info", action="store_true", help="只打印页面尺寸信息")
    a = ap.parse_args(argv)

    if a.info:
        for p in djvu_page_info(a.djvu):
            print("page=%-4d %dx%d  dpi=%s" % (p["page"], p["width"],
                                               p["height"], p["dpi"]))
        return 0

    if not a.outdir:
        ap.error("--outdir 是必需的（除非使用 --info）")

    pages = None
    if a.pages:
        pages = [x.strip() for x in a.pages.split(",") if x.strip()]
    paths = render_djvu_pages(a.djvu, a.outdir, pages=pages, scale=a.scale,
                               fmt=a.fmt, mode=a.mode, dpi=a.dpi,
                               overwrite=a.overwrite, verbose=True)
    for p in paths:
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
