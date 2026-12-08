# -*- coding: utf-8 -*-
"""弹词优先的标点训练集（pdata6）。

与 pdata4 的三处关键差异
========================
1. **修正 encode() 标签错位 bug（致命）**
   ------------------------------------------------
   pdata4 的 encode():
       toks.extend(t); labs.extend([0]*len(t)); labs.append(L2I.get(p, 0))
   每个标点都**额外 append 一个 label 元素**，于是
       len(labs) = len(toks) + 标点总数
   而 sample_to_target 用 label 的下标去切 token 流（t[s:e] / l[s:e]），
   错位量随句号数**线性累积**：第 k 句的标签会落到第 k 个字之后。
   x 与 y 长度相同但语义彻底脱钩，边界头只能学会恒预测 NONE
   → 这就是 p6/p7 句界 F1 = 0.0000 的真正原因（acc 恰好等于 NONE 先验）。

   本脚本与 pdata3 同构：
       - token 流只收汉字与换行，**标点字本身不进输入**
       - 标签挂在**句末 token** 上（labs[-1] = L2I[mark]）
   与 masked-LM 范式一致：标点从不进入输入，模型靠上下文补全。

2. **弹词监督源优先（体裁匹配）**
   ------------------------------------------------
   目标产物是**弹词**（《筆生花》《天雨花》《榴花梦》《玉钏缘》《再造天》）。
   弹词的断句规律由**七言句式 + 对仗**决定，与白话散文完全不同：
       「朔風凜冽暮冬天，冷月半輪窺繡戶」
   逗号位置由联句结构决定，不是语义停顿。
   故把「人工标点的弹词」作为监督主体：
       《榴花梦》晋江版  128 卷  406 万字  （简体，标点密度 55-63 句/千字）
       《榴花梦》1998 版 10 册  557 万字  （简体排印本，标点 32 万+）
       《再生缘》        全文     79 万字  （80 回，标点 4.3 万）
   合计约 1040 万字「七言弹词 + 人工标点」，是同体裁的黄金监督信号。

3. **金标准独立留出**
   ------------------------------------------------
   《繡像筆生花》人工精校第七回（6500 字，253 句末标点）
   —— 唯一一份逐字人工校对的**目标书**原文。
   它**不进训练**，单独产出为 gold_jingdian 评测集，
   避免用目标书自身训练再自评造成的虚高。

已知口径修正
------------
上一轮曾依据 Grep 计数断言「038-073 卷标点数骤降到 20-200，说明未校对完」。
实测逐卷统计推翻该判断：128 个分卷标点密度全部在 55-63 句/千字之间，
**全部完整校对**。本脚本按实测数据全量纳入。
另：`01_..._全文.txt`（203.7 万字）是 128 卷之和的合订本，**去重剔除**。

用法
----
    python prep_punct_data6.py --out pdata6 --total 8000000
"""
import config_paths as _cfg
import os
import re
import sys
import json
import glob
import argparse
import random
import collections

import numpy as np
import opencc


def _cn2int(s):
    """中文数字 -> 整数（用于卷号排除）。"""
    D = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
         "六": 6, "七": 7, "八": 8, "九": 9}
    if "百" in s:
        a, b = s.split("百")
        return (D.get(a, 1) if a else 1) * 100 + (_cn2int(b) if b else 0)
    if "十" in s:
        a, b = s.split("十")
        return (D.get(a, 1) if a else 1) * 10 + (D.get(b, 0) if b else 0)
    v = 0
    for c in s:
        v = v * 10 + D.get(c, 0)
    return v

BASE = _cfg.BASE
SRC = _cfg.NEWBOOK

LABELS = ["NONE", "，", "。", "？", "！"]
L2I = {l: i for i, l in enumerate(LABELS)}

RE_HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
RE_SPLIT = re.compile(r"([^。！？，、；：\n]{1,200})([。！？，、；：])")

# 繁体 EPUB 的文件名标记
TRAD_MARK = ("（繁體）", "(繁體)", "（繁体）", "(繁体)")

# ---- epub 语料的**显式**文体分类 ----
# 句长自动分类对 epub 不可靠（实测）：
#   《玉樓春》真实七言仅 10.8% / 八言 9.3%  -> 七言八言相间弹词，
#      但自动判据会把它当白话；
#   《聊斋志异》《牡丹亭》三字句占比 >10%  -> 自动判据误判为 tanci_mix。
# 故对已知书目显式指定，未列出的才走自动分类。
EPUB_CLASS = {
    # 弹词（七言八言相间）
    "玉樓春": "trad_tanci", "青樓夢": "trad_tanci", "歸蓮夢": "trad_tanci",
    "归莲梦": "tanci",
    # 戏曲
    "牡丹亭": "trad_xiqu", "桃花扇": "trad_xiqu", "長生殿": "trad_xiqu",
    "长生殿": "xiqu", "西廂記·牡丹亭·長生殿·桃花扇": "trad_xiqu",
    "西厢记 牡丹亭 长生殿 桃花扇": "xiqu",
}


def epub_class_by_name(bn):
    """按书名关键字显式判定文体；未命中返回 None（走自动分类）。"""
    stem = strip_trad_mark(os.path.splitext(bn)[0])
    for key, cls in EPUB_CLASS.items():
        if key in stem:
            # 繁体标记的文件 -> 对应的繁体类
            if any(m in bn for m in TRAD_MARK):
                if cls == "tanci":
                    cls = "trad_tanci"
                elif cls == "xiqu":
                    cls = "trad_xiqu"
            return cls
    return None


# ---------------------------------------------------------------- 语料来源
# (类别, 路径模式, 是否转繁)
#   tanci7    = 七言纯韵文弹词（榴花梦系列，实测 99.7% 七言句）
#   tanci_mix = 韵文+说白混合弹词（再生缘，65.6% 七言 + 15.2% 三字说白句）
#                —— 体例最接近目标书《筆生花》（50.1% 七言 + 26.2% 说白）
#   trad_tanci / trad_xiqu / trad / xiqu / baihua / wenyan = 通用底座
#   转繁标记 "s2t" 表示做 opencc 简→繁；"keep" 表示保持原貌
CORPUS_SPECS = [
    # ---- 弹词人工标点（简体，需转繁）----
    ("tanci7", r"榴花梦晋江版\*.txt", "s2t"),
    ("tanci7", r"榴花梦（1998版全十册）\*.txt", "s2t"),
    ("tanci_mix", r"再生缘-陈端生.txt", "s2t"),
]

# 逐卷语料：留出协议下，1998 版整册文件无法按卷剔除，
# 故改用 work/lhm_v98_vols/vNNN.txt（已按卷切好），
# 由 --vol-source 指定排除卷号。
VOL_SPECS = [
    # (类别, 目录, 文件名格式, 是否转繁)
    ("tanci7", r"work\lhm_v98_vols", "v%03d.txt", "s2t"),
]

# ---- 通用底座（直接取自 CLASSIFY / epub 目录）----
CLASSIFY = {
    "女仙外史.txt": "baihua",
    "镜花缘.txt": "baihua",
    "续金瓶梅-丁耀亢.txt": "baihua",
    "金瓶梅-兰陵笑笑生 崇祯本.txt": "baihua",
    "金瓶梅词话-兰陵笑笑生 万历本.txt": "baihua",
    "红楼梦-曹雪芹-前八十回庚辰本-後四十回程甲本.txt": "baihua",
    "永乐大典残卷.txt": "wenyan",
    "帝范.txt": "wenyan",
    "帝鉴图说.txt": "wenyan",
    "臣轨.txt": "wenyan",
}

# ---------------------------------------------------------------- 配额
# 体例匹配依据（实测，见 work/tanci_metrics.json）：
#   《榴花梦》  七言 99.7% / 说白 0.1%   -> 教「七言联句的顿挫」
#   《再生缘》  七言 65.6% / 说白 15.2%  -> 教「韵散交替」，与目标书最接近
#   《筆生花》  七言 50.1% / 说白 26.2%  -> 目标
#   故弹词整体 70%，其中混合体例 24% 优先于纯韵文 46%。
MIX = {
    "tanci_mix": 0.24,   # 再生缘：韵散混合，体例最贴目标
    "tanci7": 0.46,      # 榴花梦×2：七言纯韵文，联句顿挫规律
    "trad": 0.08,        # 原生繁体白话（epub 去冗余后）
    "trad_tanci": 0.04,  # 原生繁体弹词（epub，《青樓夢》《玉樓春》等）
    "trad_xiqu": 0.05,   # 原生繁体戏曲
    "xiqu": 0.07,        # 简体戏曲转繁
    "baihua": 0.04,      # 简体白话转繁（散文说白的断句底子）
    "wenyan": 0.02,      # 文言语录
}

# 金标准：人工精校《筆生花》第七回（进 gold_jingdian，不进训练）
GOLD_SRC = os.path.join(BASE, "work", "docx", "笔生花_精校本_第七回.txt")

# 榴花梦晋江版：留出末 4 卷做测试（同书不同卷，不进训练池）
JINJIANG_LEAVE_OUT = 4

# ---- 留出协议（2026-10-29）----
# 卷级留出：评测集用《榴花梦》1998 版卷 241~360 与晋江版卷 106~126。
# 训练源必须排除这些卷，否则评测是**同卷泄漏**。
#
# 关键事实（lhm_vol_align.py 内容级对齐实测）：
#   **晋江卷 N ≡ 1998 卷 N**，卷号一一对应；
#   晋江版是**节选本**（126 卷 vs 1998 版 360 卷），
#   1998 版卷 127~360 在晋江版里根本不存在。
#
# USE_VOL_SOURCE
#   打开后，1998 版不再用整册文件（无法按卷剔除），
#   改用 work/lhm_v98_vols/vNNN.txt 逐卷文件。
USE_VOL_SOURCE = False
EXCLUDE_V98 = set()
EXCLUDE_JJ = set()


def norm_text(s):
    s = s.replace("\r", "\n")
    s = re.sub(r"[ \t　]+", "", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s


def encode(s):
    """字符流 -> (tokens, labels)。

    与 pdata3（prep_punct_data2.py）**严格同构**：
      * token 流只收汉字与换行，标点字本身不进输入
      * 标签挂在句末 token 上
    len(tokens) == len(labels) 恒成立。

    这是 pdata4/pdata5/pdata6 之前塌缩（F1=0）的根因修复点。
    """
    toks, labs = [], []
    for m in RE_SPLIT.finditer(s):
        body, mark = m.group(1), m.group(2)
        for pi, part in enumerate(body.split("\n")):
            if pi > 0:
                toks.append("\n")
                labs.append(0)
            for c in part:
                if RE_HAN.match(c):
                    toks.append(c)
                    labs.append(0)
        if toks and mark in L2I:
            labs[-1] = L2I[mark]
    return toks, labs


def len_hist(toks, labs):
    """真实句长直方图。

    标签挂在**句末 token** 上，所以两个标点之间的 NONE token 数
    = 句长 − 1。旧版 verse_ratio 漏了 +1，把「八言句」当成了「七言句」，
    导致《榴花梦》（真七言）被判为 0%、《再生缘》《筆生花》（真八言）
    被当成 7 字句。此处按真实句长统计。
    """
    lens = []
    cur = 0
    for v in labs:
        if v > 0:
            lens.append(cur + 1)
            cur = 0
        else:
            cur += 1
    if cur:
        lens.append(cur)
    return collections.Counter(lens)


def verse_ratio(toks, labs, n=7):
    """n 字句占比 —— 弹词体例的量化指标（真实句长口径）。"""
    c = len_hist(toks, labs)
    tot = sum(c.values())
    if not tot:
        return 0.0
    return c.get(n, 0) / tot


def classify_auto(toks, labs):
    """按句长分布自动判定文体。

    《榴花梦》= 七言纯韵文（七言占比 99.7%）
    《再生缘》《玉樓春》= 韵散混合（七言 65% / 八言或三字说白并存）
    """
    c = len_hist(toks, labs)
    tot = sum(c.values())
    if not tot:
        return "baihua"
    p7 = c[7] / tot
    p8 = c[8] / tot
    p3 = c[3] / tot
    if p7 >= 0.55 or (p8 >= 0.25 and p7 >= 0.15):
        return "tanci"
    if p3 >= 0.10 and p7 < 0.55:
        return "tanci_mix"
    return "baihua"


# ---------------------------------------------------------------- 语料收集
def _read(p):
    try:
        return open(p, encoding="utf-8", errors="ignore").read()
    except Exception:
        return ""


def collect_sources(cc):
    """扫描全部语料源 -> [(tokens, labels, 类别, 名称)]"""
    out = []
    seen = set()

    def add(path, cls, conv):
        key = os.path.abspath(path)
        if key in seen:
            return
        seen.add(key)
        raw = _read(path)
        if not raw:
            return
        s = norm_text(raw)
        if conv == "s2t":
            s = cc.convert(s)
        t, l = encode(s)
        if len(t) < 4000:
            return
        # 原生繁体：按句长分布细分文体（弹词 / 戏曲 / 白话）
        if cls == "trad":
            if classify_auto(t, l) == "tanci":
                cls = "trad_tanci"
            else:
                vr7 = verse_ratio(t, l, 7)
                vr8 = verse_ratio(t, l, 8)
                if max(vr7, vr8) >= 0.20:
                    cls = "trad_xiqu"
        out.append((t, l, cls, os.path.basename(path)))

    # ---- 弹词人工标点 ----
    for cls, pat, conv in CORPUS_SPECS:
        # 逐卷模式下，1998 版改由卷文件提供，跳过整册文件（避免重复计数）
        if USE_VOL_SOURCE and "1998版" in pat:
            print("   [逐卷模式] 跳过整册源 %s" % pat)
            continue
        for p in sorted(glob.glob(os.path.join(SRC, pat.replace("\\", os.sep)))):
            bn = os.path.basename(p)
            # 合订本与 128 分卷重复，剔除
            if bn.startswith("01_RapidOCRver_") and "全文" in bn:
                print("   [去重] 剔除合订本 %s" % bn)
                continue
            if bn == "目录.txt":
                continue
            add(p, cls, conv)

    # ---- 逐卷语料（留出协议用）----
    # 1998 版整册文件无法按卷剔除，改用已切好的卷文件，
    # 按 --exclude-v98 排除留出卷。
    if USE_VOL_SOURCE:
        for cls, vdir, fmt, conv in VOL_SPECS:
            vdir = vdir.replace("\\", os.sep)
            if not os.path.isabs(vdir):
                vdir = os.path.join(BASE, vdir)
            if not os.path.isdir(vdir):
                print("   [跳过] 卷目录不存在: %s" % vdir)
                continue
            n_in = 0
            for p in sorted(glob.glob(os.path.join(vdir, "v*.txt"))):
                m = re.search(r"v(\d+)\.txt$", p)
                if not m:
                    continue
                v = int(m.group(1))
                if v in EXCLUDE_V98:
                    continue
                add(p, cls, conv)
                n_in += 1
            print("   [逐卷] %s：纳入 %d 卷，排除 %d 卷"
                  % (os.path.basename(vdir), n_in, len(EXCLUDE_V98)))

    # ---- 通用底本：直接存在于新书根 ----
    for rel, cls in CLASSIFY.items():
        p = os.path.join(SRC, rel.replace("/", os.sep))
        if os.path.exists(p):
            add(p, cls, "s2t")

    # ---- epub 语料 ----
    epub_dir = os.path.join(BASE, "work", "corpus_epub_all")
    if os.path.isdir(epub_dir):
        for p, cls in pick_epub_files(epub_dir):
            if cls == "trad":
                cls = epub_class_by_name(os.path.basename(p)) or "trad"
            elif cls is None:
                cls = epub_class_by_name(os.path.basename(p))
            add(p, cls, "keep" if (cls or "").startswith("trad") else "s2t")

    return out


def strip_trad_mark(bn):
    for m in TRAD_MARK:
        bn = bn.replace(m, "")
    return bn


def pick_epub_files(epub_dir):
    """EPUB 语料：简繁同源只留繁体版；繁体再按 7 字句占比细分文体。"""
    all_txt = sorted(glob.glob(os.path.join(epub_dir, "*.txt")))
    groups = collections.defaultdict(dict)
    for p in all_txt:
        bn = os.path.basename(p)
        base = strip_trad_mark(bn)
        is_trad = any(m in bn for m in TRAD_MARK)
        groups[base][("trad" if is_trad else "simp")] = p

    files = []
    for base, g in sorted(groups.items()):
        if "trad" in g and "simp" in g:
            files.append((g["trad"], "trad"))
        else:
            p = g.get("trad") or g.get("simp")
            if p is None:
                continue
            files.append((p, "trad" if "trad" in g else None))
    return files


def refine_trad(files):
    """把 trad 池按 7 字句占比细分：>=25% 弹词，>=13% 戏曲，其余白话。"""
    out = []
    for path, cls in files:
        if cls != "trad":
            out.append((path, cls))
            continue
        t, l = encode(norm_text(_read(path)))
        vr = verse_ratio(t, l)
        if vr >= 0.25:
            out.append((path, "trad_tanci"))
        elif vr >= 0.13:
            out.append((path, "trad_xiqu"))
        else:
            out.append((path, "trad"))
    return out


# ---------------------------------------------------------------- 采样
def sample_to_target(pool, mix, total_chars, rng):
    """按目标占比从各类池采样到总字符数；采样粒度为句子。"""
    out_units = []
    for cls, frac in mix.items():
        items = pool.get(cls, [])
        if not items:
            print("   ! %s 类无语料，跳过" % cls)
            continue
        want = int(total_chars * frac)
        got = 0
        books = []
        for t, l in items:
            ends = [i for i, v in enumerate(l) if v > 0]
            books.append([t, l, ends, 0, 0])
        order = list(range(len(books)))
        rng.shuffle(order)
        while got < want:
            progressed = False
            for i in order:
                if got >= want:
                    break
                t, l, ends, cur, prev = books[i]
                if cur >= len(ends):
                    if prev < len(t):
                        out_units.append((t[prev:], l[prev:]))
                        got += len(t) - prev
                        books[i][4] = len(t)
                    continue
                e = ends[cur] + 1
                s = prev
                books[i][3] = cur + 1
                books[i][4] = e
                out_units.append((t[s:e], l[s:e]))
                got += e - s
                progressed = True
            if not progressed:
                reset = False
                for bk in books:
                    if bk[3] >= len(bk[2]):
                        bk[3] = 0
                        bk[4] = 0
                        reset = True
                if not reset:
                    break
        print("   %-12s 取 %8d 字 (%.1f%%)" % (cls, got, got / max(1, total_chars) * 100))
    rng.shuffle(out_units)
    out_toks, out_labs = [], []
    for ut, ul in out_units:
        out_toks.extend(ut)
        out_labs.extend(ul)
    return out_toks, out_labs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(BASE, "pdata6"))
    ap.add_argument("--total", type=int, default=8_000_000)
    ap.add_argument("--seed", type=int, default=20261029)
    ap.add_argument("--holdout-vols", default="",
                    help="留出协议文件（work/holdout_vols.json）。"
                         "提供后启用逐卷模式并排除留出卷")
    args = ap.parse_args()

    global USE_VOL_SOURCE, EXCLUDE_V98, EXCLUDE_JJ
    if args.holdout_vols:
        hp = args.holdout_vols
        if not os.path.isabs(hp):
            hp = os.path.join(BASE, hp)
        with open(hp, encoding="utf-8") as f:
            hv = json.load(f)
        EXCLUDE_V98 = set(hv.get("v98", []))
        EXCLUDE_JJ = set(hv.get("jj", []))
        USE_VOL_SOURCE = True
        print("== 留出协议 ==")
        print("   排除 1998 版 %d 卷，晋江版 %d 卷" % (len(EXCLUDE_V98),
                                                      len(EXCLUDE_JJ)))

    cc = opencc.OpenCC("s2t")
    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)

    print("== 收集语料 ==")
    srcs = collect_sources(cc)
    print("   原始条目 %d" % len(srcs))

    # 榴花梦晋江版：留出末 N 卷做测试（同书不同卷，不进训练池）
    # 判据：文件名形如 `009_第七卷.txt`（1998 版是 `01_RapidOCRver_..._第1册.txt`）
    jj = [s for s in srcs if re.match(r"^\d{3}_第.*卷\.txt$", s[3])]
    jj_sorted = sorted(jj, key=lambda s: s[3])
    test_srcs = set()
    if len(jj_sorted) > JINJIANG_LEAVE_OUT:
        for s in jj_sorted[-JINJIANG_LEAVE_OUT:]:
            test_srcs.add(s[3])
            print("   [留出测试] %s" % s[3])

    # 留出协议：额外排除指定卷号的晋江版文件
    if EXCLUDE_JJ:
        n_ex = 0
        for s in srcs:
            m = re.search(r"第([一二三四五六七八九十百零]+)卷", s[3])
            if m and _cn2int(m.group(1)) in EXCLUDE_JJ:
                test_srcs.add(s[3])
                n_ex += 1
        print("   [留出协议] 额外排除晋江版 %d 卷（%s）"
              % (n_ex, sorted(EXCLUDE_JJ)[:5] + ["..."]
                 if len(EXCLUDE_JJ) > 5 else sorted(EXCLUDE_JJ)))

    pool = collections.defaultdict(list)
    for t, l, cls, name in srcs:
        if name in test_srcs:
            continue
        if cls is None:
            cls = classify_auto(t, l)
        pool[cls].append((t, l))
    print("   类别分布: %s" % {k: len(v) for k, v in pool.items()})

    print("== 按配额采样 ==")
    toks, labs = sample_to_target(pool, MIX, args.total, rng)
    assert len(toks) == len(labs), "token/label 长度不等！"
    print("   总计 %d 字符" % len(toks))

    # ---- 词表 ----
    vocab = {"\n": 0}
    for c in toks:
        if c not in vocab:
            vocab[c] = len(vocab)
    with open(os.path.join(args.out, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)

    x = np.array([vocab.get(c, 0) for c in toks], dtype=np.int32)
    y = np.array(labs, dtype=np.int64)

    # ---- train / test 划分 ----
    # test = 留出的榴花梦晋江版卷（同体裁、模型从未见过），比随机切分更有意义
    np.savez_compressed(os.path.join(args.out, "train.npz"), x=x, y=y)

    test_toks, test_labs = [], []
    for t, l, cls, name in srcs:
        if name in test_srcs:
            test_toks.extend(t)
            test_labs.extend(l)
    if test_toks:
        np.savez_compressed(os.path.join(args.out, "test.npz"),
                            x=np.array([vocab.get(c, 0) for c in test_toks], dtype=np.int32),
                            y=np.array(test_labs, dtype=np.int64))
        print("== 测试集《榴花梦》留出卷: %d 字, %d 标点 ==" %
              (len(test_toks), sum(1 for v in test_labs if v > 0)))
    else:
        cut = int(len(x) * 0.97)
        np.savez_compressed(os.path.join(args.out, "test.npz"), x=x[cut:], y=y[cut:])
        test_toks = toks[cut:]

    # ---- 金标准集：人工精校《筆生花》第七回 ----
    gold_dir = os.path.join(BASE, "gold_jingdian")
    os.makedirs(gold_dir, exist_ok=True)
    if os.path.exists(GOLD_SRC):
        gs = norm_text(cc.convert(_read(GOLD_SRC)))
        gt, gl = encode(gs)
        gv = {"\n": 0}
        for c in gt:
            if c not in gv:
                gv[c] = len(gv)
        with open(os.path.join(gold_dir, "vocab.json"), "w", encoding="utf-8") as f:
            json.dump(gv, f, ensure_ascii=False)
        np.savez_compressed(os.path.join(gold_dir, "test.npz"),
                            x=np.array([gv.get(c, 0) for c in gt], dtype=np.int32),
                            y=np.array(gl, dtype=np.int64))
        print("== 金标准《筆生花》第七回: %d 字, %d 句末标点 == "
              % (len(gt), sum(1 for v in gl if v > 0)))

    meta = {
        "total": int(len(x)),
        "train": int(len(x)),
        "test": int(len(test_toks)),
        "vocab": len(vocab),
        "mix": MIX,
        "pool": {k: len(v) for k, v in pool.items()},
        "labels": LABELS,
        "encode": "labels-on-last-token (pdata3 语义)",
        "seed": args.seed,
    }
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # ---- 落盘前的自检 ----
    print("== 自检 ==")
    print("   len(x)==len(y): %s" % (len(x) == len(y)))
    dist = collections.Counter(y.tolist())
    print("   标签分布: %s" % {LABELS[k]: v for k, v in dist.items()})
    pos = [i for i, v in enumerate(y) if v > 0]
    print("   样本片段: %s" % "".join(toks[max(0, pos[0] - 20):pos[0] + 1]))
    print("   train %d / test %d / vocab %d" % (len(x), len(test_toks), len(vocab)))


if __name__ == "__main__":
    main()
