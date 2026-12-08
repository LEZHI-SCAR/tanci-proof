# -*- coding: utf-8 -*-
"""待校对四部书的登记表（BookSpec 实例）。

把体例调研结果固化为代码，后续迁移只需改配置、不需改流程。

调研结论（2026-10-23）
----------------------
《天雨花》
  版本一  民国二十三年（1934）标点排印本   4 个 PDF，每卷约 241 页
          —— **已有标点**，可作「校对参照版」的语料来源
  版本二  清同治六年（1867）纬文堂刻本     36 个 djvu，按回命名
          —— 影印扫描件，是校对目标本体
  工具链状态：DjVu 渲染已验证可用

《榴花梦》
  01_影印全本_中国文联十册本              186 个 PDF（001_榴花夢_第一冊.pdf …）
          —— 影印扫描件（PDF 无文本层，需 OCR）
  工具链状态：PDF 渲染路径成熟（《筆生花》已跑通）

《玉钏缘》
  01_新刻玉釧緣全傳_卷一上.djvu …          63 个 djvu（按卷分，含上/下）
  27_新刻玉釧緣全傳_卷十四上.docx           1 个 docx（可能是部分卷的文本版）
          —— 影印扫描件是校对目标本体

《再造天》
  版本一  CADAL香叶阁刊本（道光本）          8 个 djvu（每 djvu 含 2 回）
  版本二  NLC锦章书局石印本（绘图本）        8 个 PDF（每册一册）
          —— 影印扫描件是校对目标本体

共同点（决定了工具链必须参数化的地方）
--------------------------------------
1. 文件名**已含卷/回/册信息** —— 这是比从版心反推更可靠的元数据来源，
   工具链应以文件名为主锚，版心为交叉校验。
2. 三种源格式并存：PDF（无文本层的扫描件）/ DjVu / 部分 docx。
3. 刻本版式：竖排、双面、版心三元组位置不固定（页尾/页首/页中）。
"""
import os, sys, re, glob

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bookkit import BookSpec, PdfSource, DjvuSource
import paths

NEWBOOK = paths.NEWBOOK


def _autodir(*parts, **kw):
    """在「新书」下**递归发现**符合条件的最深目录。

    parts    目录名关键字（全部要出现在**目录名**里）
    exts     若给出，则目录内还须含这些扩展名的文件
    """
    keys = [p for p in parts if p]
    exts = kw.get("exts")
    base = NEWBOOK
    best = None
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if not d.startswith(".")
                   and d not in ("书", "元", "宋", "明", "清")]
        nm = os.path.basename(root)
        if keys and not all(k in nm for k in keys):
            continue
        if exts:
            if not any(os.path.splitext(f)[1].lower() in exts for f in files):
                continue
        depth = root[len(base):].count(os.sep)
        if best is None or depth > best[0]:
            best = (depth, root)
    if best:
        return best[1]
    for d, p in paths.books():
        if all(k in d for k in keys):
            return p
    return os.path.join(base, *parts)


# --------------------------------------------------------------- 天雨花
# 实际目录名带作者后缀与半角括号，如「天雨花-陶贞怀/清同治六年(1867)纬文堂刻本」
TIANYUHUA_JIE = _autodir("纬文堂刻本", exts={".djvu"})
TIANYUHUA_PAI = _autodir("标点排印本", exts={".pdf"})

# --------------------------------------------------------------- 榴花梦
LIUHUA_DREAM = _autodir("影印全本", exts={".pdf"})

# --------------------------------------------------------------- 玉钏缘
YUCHUANYUAN = _autodir("玉钏缘")

# --------------------------------------------------------------- 再造天
ZAIZAOTIAN_J = _autodir("CADAL", exts={".djvu"})
ZAIZAOTIAN_S = _autodir("NLC", exts={".pdf"})

# --------------------------------------------------------------- 新书目（E-73）
ZIXUJI_MS = _autodir("子虛記", exts={".pdf"})      # 抄本 64 卷（排印本在子目录，不入源）
JINYUAN_MS = _autodir("金魚緣", exts={".pdf"})     # 抄本 10 卷（馆藏 26358，缺 2 册）


# 文件名解析：把「01_再造天_第一回至第二回」「01_新刻玉釧緣全傳_卷一上」等
# 解析成结构化信息。这是比版心更可靠的主锚。
CN_NUM = "一二三四五六七八九十百千零〇两"


def _cn2int(s):
    D = {"零": 0, "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
         "六": 6, "七": 7, "八": 8, "九": 9}
    U = {"十": 10, "百": 100, "千": 1000}
    total, section, number = 0, 0, 0
    for ch in s:
        if ch in D:
            number = D[ch]
        elif ch in U:
            u = U[ch]
            if u == 10:
                section += (number if number else 1) * 10
                number = 0
            else:
                section += number * u
                number = 0
            total += section
            section = 0
    return total + section + number


RE_HUI_RANGE = re.compile(r"第([%s]+)回(?:至第([%s]+)回)?" % (CN_NUM, CN_NUM))
RE_JUAN = re.compile(r"卷([%s]+)(上|下)?" % CN_NUM)
RE_CE = re.compile(r"第([%s]+)冊" % CN_NUM)
RE_SHU = re.compile(r"第([%s]+)回" % CN_NUM)


def parse_filename(path):
    """从文件名解析结构化元信息。

    返回 dict：
        {seq, hui, hui_end, juan, juan_part, ce, raw}
    """
    bn = os.path.basename(path)
    stem = os.path.splitext(bn)[0]
    info = {"seq": None, "hui": None, "hui_end": None, "juan": None,
            "juan_part": None, "ce": None, "raw": stem}

    m = re.match(r"^(\d+)", stem)
    if m:
        info["seq"] = int(m.group(1))

    m = RE_HUI_RANGE.search(stem)
    if m:
        info["hui"] = _cn2int(m.group(1))
        if m.group(2):
            info["hui_end"] = _cn2int(m.group(2))

    m = RE_JUAN.search(stem)
    if m:
        info["juan"] = _cn2int(m.group(1))
        info["juan_part"] = m.group(2) or ""

    m = RE_CE.search(stem)
    if m:
        info["ce"] = _cn2int(m.group(1))

    if info["hui"] is None:
        m = RE_SHU.search(stem)
        if m:
            info["hui"] = _cn2int(m.group(1))

    return info


# --------------------------------------------------------------- 注册表

def build_registry():
    """返回 [(BookSpec, 说明)] 列表。"""
    regs = []

    # 《天雨花》刻本（影印本本体）
    regs.append((BookSpec(
        name="tianyuhua_jie", title="天雨花",
        out_name="天雨花-機械校對版",
        source_dir=TIANYUHUA_JIE, source_ext=".djvu",
        kind="jie",
        banxin={"book_keys": ["天雨花", "雨花"], "layout": "vertical"},
    ), "《天雨花》清同治六年纬文堂刻本（36 djvu，按回命名）"))

    # 《天雨花》1934 排印本 —— **文字骨架源**（本轮实测结论）
    #   * 竖排，但版式规整、DB 检测器直接可用，1-2 s/页，978 页
    #   * 本身**无标点**（实测标点占比 0.1% 且全为误识），仍需模型补标点
    #   * 卷首有完整目次页 -> 60 回回目与对联可全部恢复（见 toc_layout.py）
    #   * 60 回结构，刻本为 30 回 -> 需建立回次映射
    regs.append((BookSpec(
        name="tianyuhua_pai", title="天雨花",
        out_name="天雨花-機械校對版",
        source_dir=TIANYUHUA_PAI, source_ext=".pdf",
        kind="pai",
        banxin={"book_keys": ["天雨花", "雨花"], "layout": "vertical"},
        chapters=60,
        toc_spans={"一": (1, 13), "二": (14, 29),
                   "三": (30, 45), "四": (46, 60)},
    ), "《天雨花》民国二十三年标点排印本（4 PDF，60 回，文字骨架源）"))

    # 《榴花梦》
    regs.append((BookSpec(
        name="liuhua_meng", title="榴花夢",
        out_name="榴花夢-機械校對版",
        source_dir=LIUHUA_DREAM, source_ext=".pdf",
        kind="jie",
        banxin={"book_keys": ["榴花夢", "榴花梦", "榴夢"], "layout": "vertical"},
    ), "《榴花梦》中国文联十册影印全本（186 PDF）"))

    # 《玉钏缘》
    regs.append((BookSpec(
        name="yuchuanyuan", title="玉釧緣",
        out_name="玉釧緣-機械校對版",
        source_dir=YUCHUANYUAN, source_ext=".djvu",
        kind="jie",
        banxin={"book_keys": ["玉釧緣", "玉钏缘", "釧緣"], "layout": "vertical"},
    ), "《玉钏缘》新刻全传（63 djvu，按卷分）"))

    # 《再造天》道光刻本
    regs.append((BookSpec(
        name="zaizaotian_dg", title="再造天",
        out_name="再造天-機械校對版",
        source_dir=ZAIZAOTIAN_J, source_ext=".djvu",
        kind="jie",
        banxin={"book_keys": ["再造天", "造天"], "layout": "vertical"},
    ), "《再造天》CADAL香叶阁道光本（8 djvu，每 2 回）"))

    # 《再造天》石印绘图本
    regs.append((BookSpec(
        name="zaizaotian_sh", title="再造天",
        out_name="再造天-石印本校對版",
        source_dir=ZAIZAOTIAN_S, source_ext=".pdf",
        kind="pai",
        banxin={"book_keys": ["再造天", "造天"], "layout": "vertical"},
    ), "《再造天》NLC锦章书局石印绘图本（8 PDF）"))

    # 《子虛記》抄本（E-73 新书目，64 卷对开手抄）
    regs.append((BookSpec(
        name="zixuji_ms", title="子虛記",
        out_name="子虛記-抄本校對版",
        source_dir=ZIXUJI_MS, source_ext=".pdf",
        kind="pai",
        banxin={"book_keys": ["子虛記", "子虚记"], "layout": "vertical"},
    ), "《子虛記》六十四卷抄本（GJ2306833，4013 页对开手书）"))

    # 《金魚緣》抄本（E-73 新书目，十卷对开手抄，缺 0004/0008 两册）
    regs.append((BookSpec(
        name="jinyuan_ms", title="金魚緣",
        out_name="金魚緣-抄本校對版",
        source_dir=JINYUAN_MS, source_ext=".pdf",
        kind="pai",
        banxin={"book_keys": ["金魚緣", "金鱼缘"], "layout": "vertical"},
    ), "《金魚緣》十卷抄本（馆藏 26358，8 PDF 共 583 页）"))

    return regs


def survey():
    """打印四部书的源文件盘点与文件名解析结果。"""
    import collections
    regs = build_registry()
    for spec, desc in regs:
        print("=" * 84)
        print("%s —— %s" % (spec.name, desc))
        print("  源目录: %s" % spec.source_dir)
        if not os.path.isdir(spec.source_dir):
            print("  !! 目录不存在")
            continue
        src = PdfSource(spec) if spec.source_ext == ".pdf" else DjvuSource(spec)
        files = src.list_files()
        print("  源文件: %d 个 (*%s)" % (len(files), spec.source_ext))
        tot_pages = 0
        juan = collections.Counter()
        hui = []
        for f in files:
            info = parse_filename(f)
            if info["juan"]:
                juan[info["juan"]] += 1
            if info["hui"]:
                hui.append(info["hui"])
            try:
                tot_pages += src.count_pages(f)
            except Exception as e:
                print("    !! %s: %s" % (os.path.basename(f), e))
        print("  总页数: %d" % tot_pages)
        if juan:
            print("  卷次分布: %s" % dict(sorted(juan.items())))
        if hui:
            print("  回目范围: %d ~ %d（%d 个回目）"
                  % (min(hui), max(hui), len(set(hui))))
        # 抽样文件名解析
        for f in files[:3]:
            print("     e.g. %s -> %s"
                  % (os.path.basename(f), parse_filename(f)))


if __name__ == "__main__":
    survey()
