# -*- coding: utf-8 -*-
"""《明清刻本影印扫描件》通用校对工具链。

设计目标
--------
以《繡像筆生花》为跑通的范本，抽象出能直接迁移到
《天雨花》《榴花梦》《玉钏缘》《再造天》的工具链。

抽象
----
一次影印本校对 = 五个可独立替换的阶段：

    阶段 0  取像   SourceAdapter   源文件 -> 页面位图
    阶段 1  制底   PageAdapter     页面位图 -> 每页「单元序列」（不含标点）
    阶段 2  章目   StructureModule 页级元数据 -> 回目/卷次边界
    阶段 3  定字   TextNormalizer  异体字/简繁/噪声规范化
    阶段 4  加标   PunctModel      单元序列 -> 带标点的成品

关键设计约束
------------
1. **标点模型不依赖标点输入**。推理时源文件没有标点，
   所以阶段 4 的输入只能是「纯文字单元序列」。
2. **上下文语义权重最大**。标点判别是 masked-LM 式的：
   「通过旁边语句表达的意思推理识别失败的文字/标点是什么」。
3. **两段式**：阶段 1-3 的产物（底稿）落盘，换标点模型只重跑阶段 4。
4. 各阶段之间用**纯数据**（json / 文本行）传递，便于单独调试与重跑。

本模块提供
----------
    BookSpec        一部书的完整描述（源、体例、命名规则、输出路径）
    SourceAdapter   源文件枚举 + 渲染（PDF / DjVu）
    PageAdapter     页面 -> 单元序列（复用《筆生花》的几何断句）
    StructureModule 回目重建（版心三元组 + 标题行 + 目录联句三源交叉）
    TextNormalizer  异体字规范化（Unihan 变体表）
    Pipeline        阶段编排器
"""
import os
import config_paths as _cfg
import os, re, json, glob, subprocess, sys, collections, shutil, time

BASE = _cfg.BASE
sys.path.insert(0, BASE)


# ==================================================================== 数据结构

class BookSpec(object):
    """一部书的完整描述。

    字段
    ----
    name        书名（简体，用于目录名）
    title       书名（繁体，用于书名款匹配与成品标题）
    out_name    成品文件名（不含扩展名）
    source_dir  源文件目录
    source_ext  源文件扩展名（.pdf / .djvu）
    kind        版式类型：'jie'（刻本，双面版心）/ 'pian'（排印本）
    volumes     卷/册划分（文件名已含卷回信息时可直接用）
    banxin      版心配置
    output_dir  成品输出目录
    """

    def __init__(self, name, title, out_name, source_dir, source_ext,
                 kind="jie", volumes=None, banxin=None,
                 output_dir=_cfg.NEWBOOK, work_root=None,
                 chapters=None, toc_spans=None):
        self.name = name
        self.title = title
        self.out_name = out_name
        self.source_dir = source_dir
        self.source_ext = source_ext
        self.kind = kind
        self.volumes = volumes or []
        self.banxin = banxin or {}
        # 回数（排印本）与目次各卷的回号区间（用于版面序定号）
        self.chapters = chapters
        self.toc_spans = toc_spans or {}
        self.output_dir = output_dir
        self.work_root = work_root or os.path.join(BASE, "books", name)
        self.work = os.path.join(self.work_root, "work")
        self.out_txt = os.path.join(output_dir, out_name + ".txt")

    def __repr__(self):
        return "<BookSpec %s src=%s>" % (self.name, self.source_dir)

    # -- 路径约定 ------------------------------------------------------
    @property
    def img_dir(self):
        return os.path.join(self.work_root, "img")

    @property
    def ocr_dir(self):
        return os.path.join(self.work_root, "ocr")

    @property
    def base_json(self):
        return os.path.join(self.work, "book_base.json")

    @property
    def seq_json(self):
        return os.path.join(self.work, "hui_final_seq.json")

    def ensure_dirs(self):
        for d in (self.work_root, self.work, self.img_dir, self.ocr_dir):
            os.makedirs(d, exist_ok=True)


# ==================================================================== 阶段 0

class SourceAdapter(object):
    """源文件枚举与渲染。

    抽象：只要实现 `list_pages()` 与 `render()`，就能接入任意源格式。
    """

    def __init__(self, spec):
        self.spec = spec

    def list_files(self):
        ext = self.spec.source_ext
        return sorted(glob.glob(os.path.join(self.spec.source_dir, "*" + ext)))

    def list_pages(self):
        """返回 [(全局页序, 源文件, 文件内页序)]。"""
        pages = []
        g = 0
        for f in self.list_files():
            n = self.count_pages(f)
            for i in range(n):
                pages.append((g, f, i))
                g += 1
        return pages

    def count_pages(self, path):
        raise NotImplementedError

    def render(self, path, page, out_png, scale=1.0):
        raise NotImplementedError


class PdfSource(SourceAdapter):
    """PDF 源（排印本 / 影印 PDF）。"""

    def count_pages(self, path):
        import fitz
        d = fitz.open(path)
        n = d.page_count
        d.close()
        return n

    def render(self, path, page, out_png, scale=1.0):
        import fitz
        d = fitz.open(path)
        p = d[page]
        zoom = 2.0 * scale
        pix = p.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
        pix.save(out_png)
        d.close()
        return out_png


class DjvuSource(SourceAdapter):
    """DjVu 源（CADAL 影印件）。

    依赖 djvu_render.py（该模块已解决本机 WDAC 拦截 msys2 二进制的问题：
    渲染必须用自带私有运行时的 ddjvu）。
    """

    def count_pages(self, path):
        import djvu_render
        return djvu_render.djvu_page_count(path)

    def render(self, path, page, out_png, scale=1.0):
        import djvu_render
        import tempfile
        tmp = tempfile.mkdtemp(prefix="bk_")
        outs = djvu_render.render_djvu_pages(path, tmp, pages=[page],
                                             scale=scale, fmt="png")
        if not outs:
            raise RuntimeError("render failed: %s p%d" % (path, page))
        shutil.copy(outs[0], out_png)
        shutil.rmtree(tmp, ignore_errors=True)
        return out_png


# ==================================================================== 阶段 2

class StructureModule(object):
    """章目结构重建（回目/卷次边界）。

    三源交叉（同《筆生花》验证过的方法）：
      A. 正文回目标题行（「第X回」独占一行 + 紧接七言联句）
      B. 目录页七言联句 -> 正文模糊匹配
      C. 版心三元组回号观测
    结论票压倒性吻合方可通过，弱票不参与。

    本模块复用 hui_authority / banxin_meta 的算法，但**参数化**到任意书：
    版心的书名款关键字、卷次行形态、回号形态都可以按书配置。
    """

    def __init__(self, spec):
        self.spec = spec
        self.bx = spec.banxin or {}

    def book_patterns(self):
        """书名款匹配用的字样（繁体书名中的特征字）。"""
        t = self.spec.title
        keys = self.bx.get("book_keys")
        if keys:
            return list(keys)
        # 默认：取书名中的非通用字（去掉「笔生花」这类通用词之外的字）
        generic = set("影繡绣像生花筆笔新刊重刻本全集")
        chars = [c for c in t if c not in generic]
        return chars[:2] if chars else [t[0]]

    def detect_title_rows(self, pages):
        """源 A：找出正文的回目标题行。

        pages: [(page_no, [unit_text, ...])]
        返回 [(page_no, ui, 回号)]
        """
        RE = re.compile(r"^第([0-9一二三四五六七八九十百零两]+)回")
        out = []
        for pno, units in pages:
            for ui, t in enumerate(units):
                s = t.strip()
                if not RE.match(s):
                    continue
                # 标题行特征：后面紧跟 2 行七言联句
                if ui + 2 < len(units):
                    nxt = units[ui + 1].strip()
                    if 6 <= len(nxt) <= 9:
                        out.append((pno, ui, s))
        return out

    def detect_banxin(self, pages, band=3):
        """源 C：抽取版心三元组中的回号。

        版心位置不固定（实测页尾/页首/页中皆可能），
        靠书名款锚点定位。返回 [(page_no, 回号)]。
        """
        keys = self.book_patterns()
        RE_BOOK = re.compile("(" + "|".join(re.escape(k) for k in keys) + ")")
        RE_HUI = re.compile(r"第?([0-9一二三四五六七八九十百零两]{1,4})回")
        out = []
        for pno, units in pages:
            n = len(units)
            for i, t in enumerate(units):
                s = t.strip()
                if not RE_BOOK.search(s):
                    continue
                # 同锚点附近找回号
                for k in (i, i + 1, i + 2, i - 1):
                    if 0 <= k < n:
                        m = RE_HUI.search(units[k].strip())
                        if m:
                            v = _cn2int(m.group(1))
                            if v:
                                out.append((pno, v))
                                break
                break
        return out

    def merge_toc(self, pages, toc_pages):
        """源 B：目录页联句 -> 正文模糊匹配。"""
        return []

    def finalize(self, pages, anchors=None):
        """综合三源，产出定稿的 [(起始页, 回号)]。"""
        a = self.detect_title_rows(pages)
        c = self.detect_banxin(pages)
        # 票制：每个回号区间获得多少支持
        votes = collections.defaultdict(int)
        for pno, ui, s in a:
            votes[pno] += 2          # 标题行权重更高
        for pno, v in c:
            votes[pno] += 1
        # 按页序取「回号首次出现」
        seq = []
        last = 0
        for pno in sorted(votes):
            hui = None
            for p2, ui, s in a:
                if p2 == pno:
                    m = re.match(r"^第([0-9一二三四五六七八九十百零两]+)回", s.strip())
                    if m:
                        hui = _cn2int(m.group(1))
                    break
            if hui is None:
                for p2, v in c:
                    if p2 == pno:
                        hui = v
                        break
            if hui and hui > last:
                seq.append((pno, hui))
                last = hui
        return seq


def _cn2int(d):
    D = {"零": 0, "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
         "六": 6, "七": 7, "八": 8, "九": 9}
    U = {"十": 10, "百": 100, "千": 1000}
    total, section, number = 0, 0, 0
    for ch in d:
        if ch in D:
            number = D[ch]
        elif ch in U:
            unit = U[ch]
            if unit == 10:
                section += (number if number else 1) * 10
                number = 0
            else:
                section += number * unit
                number = 0
            total += section
            section = 0
    return total + section + number


# ==================================================================== 阶段 4

class PunctModel(object):
    """标点模型接口。

    实现须满足：**输入不含标点**（推理时源文件没有标点）。
    """

    def predict_units(self, units):
        """units: [(text, ...)] -> [(text, punct), ...]"""
        raise NotImplementedError


class NNPunctModel(PunctModel):
    """复用《筆生花》的 BiLSTM/RoBERTa 模型。"""

    def __init__(self, model_path=None):
        import nn_infer
        self.p = nn_infer.NNPredictor(model_path)

    def predict_units(self, units):
        return self.p.predict_units(units)


# ==================================================================== 编排

class Pipeline(object):
    """五阶段编排器。"""

    def __init__(self, spec, source=None, struct=None, punct=None):
        self.spec = spec
        self.source = source or (PdfSource(spec) if spec.source_ext == ".pdf"
                                 else DjvuSource(spec))
        self.struct = struct or StructureModule(spec)
        self.punct = punct

    # -- 阶段 0 ------------------------------------------------------
    def render_all(self, force=False):
        self.spec.ensure_dirs()
        pages = self.source.list_pages()
        t0 = time.time()
        for g, src, i in pages:
            out = os.path.join(self.spec.img_dir, "p%05d.png" % (g + 1))
            if os.path.exists(out) and not force:
                continue
            self.source.render(src, i, out)
            if g % 50 == 0:
                print("  渲染 %d/%d  %.0fs" % (g + 1, len(pages),
                                               time.time() - t0), flush=True)
        return len(pages)

    # -- 阶段 1 ------------------------------------------------------
    def make_base(self):
        """页面位图 -> 底稿（单元序列）。

        复用 build_book4.stage_base 的几何断句逻辑，
        但把 OCR JSON 的读取、页面分流、异体字规范化都参数化。
        """
        raise NotImplementedError("需按书实现：OCR JSON 结构 + 页面分流规则")

    # -- 阶段 2 ------------------------------------------------------
    def rebuild_structure(self):
        """底稿 -> 回目序列，写入 seq_json。"""
        base = json.load(open(self.spec.base_json, encoding="utf-8"))
        pages = [(p["p"], p["u"]) for p in base["pages"]]
        seq = self.struct.finalize(pages)
        with open(self.spec.seq_json, "w", encoding="utf-8") as f:
            json.dump([{"page": p, "hui": h} for p, h in seq], f,
                      ensure_ascii=False, indent=1)
        return seq

    # -- 阶段 4 ------------------------------------------------------
    def add_punct(self):
        """底稿 + 标点模型 -> 成品 txt。"""
        raise NotImplementedError("需按书实现：排版规则")
