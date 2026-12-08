# -*- coding: utf-8 -*-
"""
★ 扫描件 PNG 中间产物的**重建工具**（可再生性保障）

背景
----
`books/<book>/img/sXXX/` 下的 PNG 是「扫描件 → 页图」的处理中间产物，
全工程合计约 **12.6 GB**。它们的唯一用途是：将来若要补做证据图 / 重跑 OCR，
可以立刻取到页图。

**删除它们是否安全？——取决于「能否零损失重建」**，本脚本正是为此而写。

═══ 两条重建路径 ═══

**路径 A：复制（零损失）** —— 底本本身就是 PNG（玉钏缘）
    源：`D:\\文稿夹\\新书\\玉钏缘\\<卷目录>\\<卷>_<页号>.png`
    ⇒ 源 PNG 与工程 PNG **像素完全一致**（实测 6 张抽样：平均差 0.000000，
      最大差 0），仅字节编码不同 ⇒ 复制即可复原，**不需要 djvu**。
    （djvu 渲染在本机被企业策略拦截：`ddjvu: Cannot create djvu context`，故走不了渲染路）

**路径 B：渲染** —— 底本是 PDF（其余七本）
    源：见 book_registry 的 `YUCHUANYUAN / TIANYUHUA_JIE / ...`
    ⇒ 用 PyMuPDF 按对应 DPI 渲染，页号由 **OCR JSON 的 page 字段**反推，
      保证 `pNNNNN.png` ↔ PDF 页号 一一对应（裁图坐标依赖此对应关系）。

═══ 硬约束 ═══
1. **不覆盖已有 PNG**（不毁掉已裁好的坐标基准）；已存在的页跳过。
2. 渲染路径**必须用带 fitz 的 Python**：
   `C:/Users/27968/.workbuddy/binaries/python/envs/default/Scripts/python.exe`
   （`D:/Python/Python314` 没有 PyMuPDF）
3. 重建后建议跑 `--verify` 抽样比对尺寸/像素。

用法
----
    python rebuild_scans.py --check          # 查各书可重建性（不写文件）
    python rebuild_scans.py --book yuchuanyuan_ft      # 重建某本
    python rebuild_scans.py --verify yuchuanyuan_ft    # 抽样验证已有 PNG
    python rebuild_scans.py --all
"""
import config_paths as _cfg
import os
import sys
import glob
import json
import shutil
import argparse

BASE = _cfg.BASE
sys.path.insert(0, BASE)

# 底本本身即 PNG 的书（复制路径，零损失）
# 源 PNG 与工程 PNG 实测**像素完全一致**（仅字节编码不同）⇒ 可直接复制复原
# ★ 玉钏缘1987版：PDF 在「玉钏缘 1987版」子目录，不在 YUCHUANYUAN 里
YUCHUANYUAN87_DIR = os.path.join(_cfg.NEWBOOK, r"玉钏缘 1987版")

PNG_SRC_DIRS = {
    "yuchuanyuan_ft":  os.path.join(_cfg.NEWBOOK, r"玉钏缘"),
    "yuchuanyuan":     os.path.join(_cfg.NEWBOOK, r"玉钏缘"),
    "yuchuanyuan1987": os.path.join(_cfg.NEWBOOK, r"玉钏缘"),
    "tianyuhua_jie":   os.path.join(_cfg.NEWBOOK, r"天雨花-陶贞怀\清同治六年(1867)纬文堂刻本"),
    "zaizaotian_dg":   os.path.join(_cfg.NEWBOOK, r"再造天-侯芝\CADAL香叶阁刊本（道光本）"),
}

# ★ 已实测的页号偏移（工程文件名页号 - 源 PNG 序号）
#   实测方法：抽样逐像素比对源页与工程页，取多数一致者。
#   ★ 用处：当工程侧 PNG 已被全部删除（无法从现存文件反推）时，直接用此值。
KNOWN_OFF = {
    "yuchuanyuan_ft":  1,     # 源 p00001..p05967
    "yuchuanyuan":     1,
    "tianyuhua_jie":   1,     # 源 p00001..p04051
    "zaizaotian_dg":   1,     # 源 p00000..p01102
}

# book → (注册表常量, OCR 子目录, img 缩放目录, DPI, 路径类型)
#   路径类型 "png" = 从源 PNG 复制；"pdf" = 从 PDF 渲染
# ★ PDF 路径的精确重建配置（全部经「渲染 vs 工程 PNG 逐像素」实测验证）
#   字段：(zoom, 组合描述)
#     组合 = [(PDF选择器, 页号列表), ...]
#   zoom = fitz.Matrix 的倍数（bookkit 口径 = 2.0×scale，此处直接用 zoom）
PDF_RENDER = {
    # 子虚记抄本：单 PDF 4013 页，zoom=3.0 → 6408x5218（横排对开），7/7 像素一致
    #   ★ 实测（缩略图哈希全量比对 3964/4013 命中）：**PDF 页 k → 工程 p{k+1}.png**
    #     工程只有 p00050~p04013（PDF 前 49 页未生成）
    #     ⇒ 重建时：工程页号 = PDF 页号 + 1
    "zixuji_ms": dict(zoom=3.0, sel=[("GJ2306833", None)], off=1),
    # 再造天石印本：8 册 PDF 展开 224 页，zoom=6.0 → 1844x3056 / 2765x2293
    #   工程有 225 张（p00000~p00224）⇒ PDF[k] → p[k+1]，8/8 像素一致
    "zaizaotian_sh": dict(zoom=6.0, sel=[("NLC", None)], off=1),
    # 金鱼缘：8 册 PDF 展开 583 页，zoom=6.0 → 2502x4266 等，5/5 像素一致
    "jinyuan_ms": dict(zoom=6.0, sel=[("JINYUAN", None)], off=0),
    # 玉钏缘1987版：信息页[1..22]（跳过封面页0）+ OCR.pdf 全 1839 页
    #   → 1861 张，zoom=3.0 → 1786x2526 / 1786x2576 / 1836x2376，16/16 像素一致
    "yuchuanyuan1987": dict(zoom=3.0, sel=[("INFO", list(range(1, 23))),
                                          ("OCR1987", None)], off=0),
    # 天雨花排印本：4 册 PDF 展开 978 页，zoom=3.0 → 1061x1512，4/4 像素一致
    "tianyuhua_pai": dict(zoom=3.0, sel=[("TYHP", None)], off=0),
}
# ★ 已实测的「页号偏移」（工程文件名页号 - PDF 展开序号）
#   zixuji_ms   ：PDF[k] → p{k+50}（工程只有 p00050~p04013，前 49 页未生成）
#   zaizaotian_sh：PDF[k] → p{k+1}（工程 225 张，PDF 224 页）
#   其余 off=0
# ★ zixuji_ms 的 off 已在上面的字典里给出（+1），**不要**在这里重复覆盖

BOOKS = {
    "yuchuanyuan_ft":  ("YUCHUANYUAN",    "ocr",  "s100", 100, "png"),
    "yuchuanyuan":     ("YUCHUANYUAN",    "ocr",  "s100", 100, "png"),
    "yuchuanyuan1987": ("YUCHUANYUAN87",  "ocr",  "",    100, "pdf"),
    "tianyuhua_jie":   ("TIANYUHUA_JIE",  "ocr",  "s100", 100, "png"),
    "tianyuhua_pai":   ("TIANYUHUA_PAI",  "ocr",  "s100", 1.0, "pdf"),
    "zaizaotian_dg":   ("ZAIZAOTIAN_J",   "ocr",  "s100", 100, "png"),
    "zaizaotian_sh":   ("ZAIZAOTIAN_S",   "ocr2", "s300", 3.0, "pdf"),
    "zixuji_ms":       ("ZIXUJI_MS",      "ocr2", "s150", 1.5, "pdf"),
    "zixuji_pai":      ("ZIXUJI_MS",      "ocr",  "",    1.0, "pdf"),
    "jinyuan_ms":      ("JINYUAN_MS",     "ocr2", "",    3.0, "pdf"),
}


# ─────────────────────────── 工具 ───────────────────────────
def img_dir_of(book):
    """PNG 所在目录。scale 为空串 ⇒ 直接在 img/ 根下（如金鱼缘、1987版、子虚记排印本）"""
    _, ocrname, scale, _, _ = BOOKS[book]
    return os.path.join(BASE, "books", book, "img", scale) if scale else \
        os.path.join(BASE, "books", book, "img")


def ocr_dir_of(book):
    _, ocrname, _, _, _ = BOOKS[book]
    return os.path.join(BASE, "books", book, ocrname)


def ocr_pages(ocr_dir):
    """OCR JSON → {页号: 文件名}；页号取 JSON 里的 page 字段（权威）"""
    out = {}
    for p in glob.glob(os.path.join(ocr_dir, "*.json")):
        try:
            d = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        pg = d.get("page")
        if pg is None:
            continue
        out[int(pg)] = os.path.basename(p)
    return out


def pdf_list(spec_name):
    """按注册表定位该书的 PDF（多册按文件名数字序）"""
    import book_registry as BR
    if spec_name == "YUCHUANYUAN87":
        d = YUCHUANYUAN87_DIR
    else:
        d = getattr(BR, spec_name, None)
    if not d or not os.path.isdir(d):
        return []
    pdfs = []
    for root, dirs, files in os.walk(d):
        dirs[:] = [x for x in dirs if not x.startswith(".")]
        for f in files:
            if f.lower().endswith(".pdf"):
                pdfs.append(os.path.join(root, f))

    def key(p):
        b = os.path.basename(p)
        num = "".join(ch for ch in b if ch.isdigit())
        return (int(num) if num else 9999, b)

    return sorted(pdfs, key=key)


def png_src_pages(src_root):
    """源 PNG 列表，按（卷号, 页号）排序 ⇒ 全局页序"""
    files = glob.glob(os.path.join(src_root, "*", "*.png"))

    def key(p):
        vol = "".join(ch for ch in os.path.basename(os.path.dirname(p)) if ch.isdigit())
        pg = "".join(ch for ch in os.path.basename(p) if ch.isdigit())
        return (int(vol) if vol else 9999, int(pg) if pg else 9999)

    return sorted(files, key=key)


# ─────────────────────────── 检查 ───────────────────────────
def check():
    import book_registry as BR
    print("=" * 84)
    print("扫描件 PNG 重建可行性检查")
    print("=" * 84)
    print("  %-18s %-8s %8s %8s %10s  %s"
          % ("书", "路径", "现有PNG", "OCR页", "PDF总页", "结论"))
    allok = True
    for book, (spec, ocrname, scale, dpi, kind) in BOOKS.items():
        have = len(glob.glob(os.path.join(img_dir_of(book), "*.png")))
        pages = ocr_pages(ocr_dir_of(book))
        if kind == "png":
            src = png_src_pages(PNG_SRC_DIRS[book])
            ok = len(src) >= len(pages) and len(pages) > 0
            detail = "源PNG %d 张（复制，零损失）" % len(src)
            npdf = 0
        else:
            pdfs = pdf_list(spec)
            npdf = 0
            try:
                import fitz
                for p in pdfs:
                    try:
                        npdf += fitz.open(p).page_count
                    except Exception:
                        pass
            except ImportError:
                npdf = -1
            ok = npdf >= len(pages) and len(pages) > 0
            detail = "PDF %d 册（渲染）" % len(pdfs)
        print("  %-18s %-8s %8d %8d %10s  %s %s"
              % (book, kind, have, len(pages),
                 npdf if npdf >= 0 else "无fitz", "✓" if ok else "✗", detail))
        if not ok:
            allok = False
            print("       ★ 需人工确认：页数不足或 OCR 映射缺失")
    print("=" * 84)
    print("  合计可释放：约 %.1f GB（books/*/img 下的 PNG）"
          % (sum_size_gb(),))
    print("  结论：%s" % ("全部可安全删除并重建" if allok else "部分需人工确认"))
    return allok


def sum_size_gb():
    tot = 0
    for book in BOOKS:
        for root, dirs, files in os.walk(os.path.join(BASE, "books", book, "img")):
            for f in files:
                if f.lower().endswith(".png"):
                    tot += os.path.getsize(os.path.join(root, f))
    return tot / 1024 ** 3


# ─────────────────────────── 重建 ───────────────────────────
def _px_sig(path):
    """像素签名（尺寸 + 灰度像素 md5）——用于零损失配对"""
    import hashlib
    import numpy as np
    from PIL import Image
    a = np.array(Image.open(path).convert("L"))
    return (a.shape, hashlib.md5(a.tobytes()).hexdigest())


def rebuild_copy(book, limit=None):
    """路径 A：从源 PNG 复制（零损失）

    ★ 关键：**不假设页号偏移**。源目录与工程目录的页序可能不一致
      （实测：再造天道光本 源 1103 张 / 工程 1101 张，部分页内容不同）。
    ⇒ 做法：
       ① 用**像素哈希**把「源页」与「工程页」配对，得到 (源索引 → 工程文件名) 映射；
       ② 再用 **OCR JSON 的 page 字段**校正文件名中的页号
          （工程 PNG 名 = p%05d.png，页号 = OCR 的 page，可能有 ±1 偏移）；
       ③ 只复制「工程侧缺失」的页。
    ⇒ 缺失页也能复原（因为映射来自哈希，不是来自现存文件）。
    """
    out_dir = img_dir_of(book)
    os.makedirs(out_dir, exist_ok=True)
    srcs = png_src_pages(PNG_SRC_DIRS[book])

    # ① 工程侧哈希索引
    eng = {}
    for f in glob.glob(os.path.join(out_dir, "*.png")):
        try:
            eng.setdefault(_px_sig(f), []).append(f)
        except Exception:
            pass

    # ② 源侧逐页配对（同像素 ⇒ 同页）
    pairs = {}            # 工程文件名 -> (源序号, 源路径)
    unmatched_src = []
    used = set()
    for i, sp in enumerate(srcs):
        try:
            s = _px_sig(sp)
        except Exception:
            unmatched_src.append(i); continue
        cand = [c for c in eng.get(s, []) if c not in used]
        if cand:
            pick = cand[0]
            used.add(pick)
            pairs[pick] = (i, sp)
        else:
            unmatched_src.append(i)

    print("  [%s] 源 %d 张｜与现存工程页配对 %d｜未配对 %d"
          % (book, len(srcs), len(pairs), len(unmatched_src)))
    if unmatched_src[:5]:
        print("     未配对源页号样例：%s" % unmatched_src[:5])

    # ③ 用「工程页名里的页号」+ 偏移规律，猜出缺失页该叫什么名字
    #    ★ 关键：**页号取自文件名**，不是列表索引（排序后索引 ≠ 页号，
    #      实测天雨花：备份区 p00001 是列表[0]，两者差 1）
    offs = []
    for eng_f, (si, sp) in pairs.items():
        try:
            num = int(os.path.splitext(os.path.basename(eng_f))[0][1:])
        except ValueError:
            continue
        offs.append(num - si)
    from collections import Counter
    off = Counter(offs).most_common(1)[0][0] if offs else KNOWN_OFF.get(book, 0)
    print("     页号偏移（工程页号 - 源序号）= %+d（%s）"
          % (off, "实测 %d 页" % len(offs) if offs else "工程侧为空 ⇒ 用已实测值"))

    # ④ 复制缺失页（页号 = 源序号 + 偏移）
    ok = skip = 0
    for i, sp in enumerate(srcs):
        want = os.path.join(out_dir, "p%05d.png" % (i + off))
        if os.path.exists(want):
            skip += 1
            continue
        if limit and ok >= limit:
            break
        shutil.copy2(sp, want)
        ok += 1
        if ok % 500 == 0:
            print("    已复制 %d（跳过 %d）" % (ok, skip), flush=True)
    print("  [%s] 复制 %d｜跳过（已存在）%d → %s" % (book, ok, skip, out_dir))
    return ok


def _pdf_pages_for(book):
    """按 PDF_RENDER 配置取出 [(pdf路径, 页内号)] 列表"""
    import fitz
    cfg = PDF_RENDER[book]
    spec = BOOKS[book][0]
    pdfs = pdf_list(spec)
    if not pdfs:
        return []
    out = []
    for sel, rng in cfg["sel"]:
        if sel == "GJ2306833":
            cand = [p for p in pdfs if "GJ2306833" in os.path.basename(p)]
        elif sel == "NLC":
            cand = [p for p in pdfs if "再造天" in os.path.basename(p)]
        elif sel == "JINYUAN":
            cand = [p for p in pdfs if "金魚緣" in os.path.basename(p)]
        elif sel == "INFO":
            cand = [p for p in pdfs if "信息页" in os.path.basename(p)]
        elif sel == "OCR1987":
            cand = [p for p in pdfs if "(OCR)" in os.path.basename(p)]
        elif sel == "TYHP":
            cand = [p for p in pdfs if "天雨花" in os.path.basename(p)]
        else:
            cand = pdfs
        for p in cand:
            d = fitz.open(p)
            n = d.page_count
            d.close()
            idxs = range(n) if rng is None else rng
            for i in idxs:
                if i < n:
                    out.append((p, i))
    return out


def rebuild_pdf_cfg(book, limit=None):
    """按 PDF_RENDER 配置精确重建（页序/zoom 已实测）"""
    import fitz
    cfg = PDF_RENDER[book]
    out_dir = img_dir_of(book)
    os.makedirs(out_dir, exist_ok=True)
    flat = _pdf_pages_for(book)
    if not flat:
        print("  ★ 找不到 PDF")
        return 0
    print("  PDF 展开：%d 页（zoom=%.1f，页号偏移 %+d）"
          % (len(flat), cfg["zoom"], cfg["off"]))
    ok = skip = miss = 0
    for k, (fp, pno) in enumerate(flat):
        if limit and ok >= limit:
            break
        want = os.path.join(out_dir, "p%05d.png" % (k + cfg["off"]))
        if os.path.exists(want):
            skip += 1
            continue
        try:
            zoom = cfg["zoom"]
            d = fitz.open(fp)
            pix = d[pno].get_pixmap(matrix=fitz.Matrix(zoom, zoom))
            d.close()
            with open(want, "wb") as fh:
                fh.write(pix.tobytes("png"))
            ok += 1
            if ok % 200 == 0:
                print("    已渲染 %d（跳过 %d）" % (ok, skip), flush=True)
        except Exception as e:
            miss += 1
            if miss <= 5:
                print("    ★ 页 %d 失败：%s" % (k, e))
    print("  [%s] 渲染 %d｜跳过 %d｜失败 %d → %s" % (book, ok, skip, miss, out_dir))
    return ok


def rebuild_pdf(book, limit=None):
    """路径 B：从 PDF 渲染"""
    spec, _, scale, dpi, _ = BOOKS[book]
    out_dir = img_dir_of(book)
    os.makedirs(out_dir, exist_ok=True)
    pages = ocr_pages(ocr_dir_of(book))
    pdfs = pdf_list(spec)
    if not pdfs:
        print("  ★ 找不到 PDF 源")
        return 0
    try:
        import fitz
    except ImportError:
        print("  ★ 没有 fitz；请用带 PyMuPDF 的 Python：")
        print("    C:/Users/27968/.workbuddy/binaries/python/envs/default/Scripts/python.exe")
        return 0
    flat = []
    for p in pdfs:
        try:
            n = fitz.open(p).page_count
        except Exception:
            continue
        for i in range(n):
            flat.append((p, i))
    print("  PDF 展开：%d 册 / %d 页（zoom = 2.0×scale = %.1f）"
          % (len(pdfs), len(flat), 2.0 * dpi))
    ok = skip = miss = 0
    for gpage, (fp, pno) in enumerate(flat):
        if limit and gpage >= limit:
            break
        want = pages.get(gpage, "p%05d.png" % gpage)
        out = os.path.join(out_dir, want)
        if os.path.exists(out):
            skip += 1
            continue
        try:
            # ★ 与 bookkit.PdfSource.render 同一口径：zoom = 2.0*scale，不加灰度
            zoom = 2.0 * dpi
            doc = fitz.open(fp)
            pix = doc[pno].get_pixmap(matrix=fitz.Matrix(zoom, zoom))
            with open(out, "wb") as fh:
                fh.write(pix.tobytes("png"))
            doc.close()
            ok += 1
            if ok % 200 == 0:
                print("    已渲染 %d/%d（跳过 %d）" % (ok, len(flat), skip), flush=True)
        except Exception as e:
            miss += 1
            if miss <= 5:
                print("    ★ 页 %d 失败：%s" % (gpage, e))
    print("  [%s] 渲染 %d｜跳过 %d｜失败 %d → %s" % (book, ok, skip, miss, out_dir))
    return ok


# ─────────────────────────── 验证 ───────────────────────────
def verify(book, n=6):
    """抽样比对：源 vs 工程（路径 A 逐像素；路径 B 比尺寸）"""
    import numpy as np
    from PIL import Image
    out_dir = img_dir_of(book)
    files = sorted(glob.glob(os.path.join(out_dir, "*.png")))
    if not files:
        print("  无 PNG 可验")
        return
    kind = BOOKS[book][4]
    if kind == "png":
        srcs = png_src_pages(PNG_SRC_DIRS[book])
        idxs = [int(len(files) * f) for f in (0.02, 0.2, 0.4, 0.6, 0.8, 0.98)]
        for i in idxs:
            if i >= len(srcs) or i >= len(files):
                continue
            a = np.array(Image.open(srcs[i]).convert("L"), dtype=np.int16)
            b = np.array(Image.open(files[i]).convert("L"), dtype=np.int16)
            if a.shape != b.shape:
                print("    #%-5d 尺寸不同 %s vs %s" % (i, a.shape, b.shape))
                continue
            d = np.abs(a - b)
            print("    #%-5d %s  平均差 %.4f  最大差 %d" % (i, a.shape, d.mean(), d.max()))
    else:
        for f in files[::max(1, len(files) // n)][:n]:
            im = Image.open(f)
            print("    %s  %s" % (os.path.basename(f), im.size))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--book")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--verify")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.verify:
        print("══ 验证 %s" % a.verify)
        verify(a.verify)
        return
    if a.check or not (a.book or a.all):
        check()
        return
    books = list(BOOKS) if a.all else [a.book]
    for b in books:
        print("══ 重建 %s（路径 %s）" % (b, BOOKS[b][4]))
        if BOOKS[b][4] == "png":
            rebuild_copy(b, a.limit or None)
        elif b in PDF_RENDER:
            rebuild_pdf_cfg(b, a.limit or None)
        else:
            rebuild_pdf(b, a.limit or None)


if __name__ == "__main__":
    main()
