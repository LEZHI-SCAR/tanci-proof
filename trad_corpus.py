# -*- coding: utf-8 -*-
"""繁体语料采集与增强。

用户判断
--------
「后续新书中也会加入校对完善的繁体古典小说（可能是你已经用简体读过的内容），
或许会更有利于后续识别校对繁体刊印版扫描件，因为纯简体训练集可能不容易
理解繁体上下文，可以留意一下」

本模块的落地
------------
1. **采集**：扫描 `D:/文稿夹/新书` 下所有 txt/epub，把繁体文本挑出来。
   判据：严格一对一简繁配对字表的繁体占比（见 trad_scan.py）。
2. **双向增强**（关键）：
   - 繁体原文直接入训练集（原生繁体上下文）；
   - 把已有的**简体**语料批量转成繁体（zhconv s2t），得到等量的「简体语料
     繁体镜像」。这样模型同时见过两种字形下的同一套语义，
     消除「繁体刊印扫描件 -> 简体模型」的域失配。
   - 反向亦可：把繁体语料转简体，补足简体侧。
3. **标注一致性**：转换只改字形不改标点，故标点标签保持有效。

输出
----
    work/trad_corpus/trad_raw/   收集到的繁体原文（按来源分文件）
    work/trad_corpus/simp2trad/  简体语料的繁体镜像
    work/trad_manifest.json      采集清单与统计
"""
import os
import config_paths as _cfg
import os, sys, re, json, glob, hashlib, shutil, collections

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trad_scan

BASE = _cfg.BASE
OUT = os.path.join(BASE, "work", "trad_corpus")
NEWBOOK = _cfg.NEWBOOK
EPUB_TXT = os.path.join(BASE, "work", "epub_txt")

MIN_LEN = 5000          # 小于此长度不收
TRAD_RATIO_MIN = 0.60   # 繁体占比阈值


# ---------------------------------------------------------------- 收集

def _read(path):
    for enc in ("utf-8", "utf-8-sig", "gb18030", "big5"):
        try:
            return open(path, encoding=enc).read()
        except Exception:
            continue
    return None


def collect_trad_files(roots=None, min_len=MIN_LEN, ratio_min=TRAD_RATIO_MIN):
    """扫描目录，返回 [(路径, 繁体占比, 文本)]。"""
    roots = roots or [NEWBOOK]
    found = []
    for root in roots:
        for path in sorted(glob.glob(os.path.join(root, "**", "*.txt"), recursive=True)):
            base = os.path.basename(path)
            if base.startswith("繡像筆生花-機械校對版"):   # 我们的产物，不作语料
                continue
            try:
                if os.path.getsize(path) < min_len:
                    continue
            except OSError:
                continue
            text = _read(path)
            if not text:
                continue
            ratio, dt, ds = trad_scan.scan(text)
            if ratio is None or ratio < ratio_min:
                continue
            found.append((path, ratio, text))
    return found


def collect_trad_epub(txtdir=EPUB_TXT, ratio_min=TRAD_RATIO_MIN):
    """检查 EPUB 抽取文本里是否已有繁体。"""
    out = []
    if not os.path.isdir(txtdir):
        return out
    for path in sorted(glob.glob(os.path.join(txtdir, "*.txt"))):
        text = _read(path)
        if not text:
            continue
        ratio, dt, ds = trad_scan.scan(text)
        if ratio is not None and ratio >= ratio_min:
            out.append((path, ratio, text))
    return out


# ---------------------------------------------------------------- 增强

def to_trad(text):
    import zhconv
    return zhconv.convert(text, "zh-hant")


def to_simp(text):
    import zhconv
    return zhconv.convert(text, "zh-hans")


def _hash8(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:10]


def build_simp2trad(src_dir, dst_dir, min_len=2000):
    """把简体语料批量转繁体，写到 dst_dir/<hash8>_<basename>。"""
    os.makedirs(dst_dir, exist_ok=True)
    n = 0
    for path in sorted(glob.glob(os.path.join(src_dir, "*.txt"))):
        text = _read(path)
        if not text or len(text) < min_len:
            continue
        ratio, _, _ = trad_scan.scan(text)
        if ratio is not None and ratio > 0.35:
            continue   # 已是繁体，跳过
        out = os.path.join(dst_dir, "%s_%s" % (_hash8(path), os.path.basename(path)))
        with open(out, "w", encoding="utf-8") as f:
            f.write(to_trad(text))
        n += 1
    return n


# ---------------------------------------------------------------- 主流程

def main():
    import zhconv  # noqa
    raw_dir = os.path.join(OUT, "trad_raw")
    os.makedirs(raw_dir, exist_ok=True)
    manifest = {"books": [], "generated_at": time_stamp()}

    print("=" * 78)
    print("阶段 1：扫描新书目录，收集繁体文本")
    print("=" * 78)
    found = collect_trad_files()
    total_chars = 0
    by_source = collections.defaultdict(list)
    for path, ratio, text in found:
        rel = os.path.relpath(path, NEWBOOK)
        by_source[rel.split(os.sep)[0]].append((path, ratio, text))
        total_chars += len(text)

    for src, items in sorted(by_source.items()):
        schars = sum(len(t) for _, _, t in items)
        print("  %-24s %3d 个文件  %8d 字符" % (src, len(items), schars))
        manifest["books"].append({"source": src, "files": len(items),
                                  "chars": schars})
    print("  合计：%d 文件 / %d 字符" % (len(found), total_chars))

    # 落盘：同一来源目录下的文件合并，便于按书取用
    for src, items in sorted(by_source.items()):
        d = os.path.join(raw_dir, src)
        os.makedirs(d, exist_ok=True)
        for path, ratio, text in items:
            dst = os.path.join(d, os.path.basename(path))
            if not os.path.exists(dst):
                with open(dst, "w", encoding="utf-8") as f:
                    f.write(text)

    print()
    print("=" * 78)
    print("阶段 2：简体语料 -> 繁体镜像（消除字形域失配）")
    print("=" * 78)
    # 简体源：荣耀笔记（大量简体）+ 新书根目录 txt
    srcs = [os.path.join(NEWBOOK, "荣耀笔记-20261002-230532-txt-多文件"),
            EPUB_TXT]
    ngen = 0
    for s in srcs:
        if not os.path.isdir(s):
            continue
        dst = os.path.join(OUT, "simp2trad", os.path.basename(s))
        k = build_simp2trad(s, dst)
        ngen += k
        print("  %-50s -> %3d 个" % (os.path.basename(s), k))
    manifest["simp2trad_generated"] = ngen

    print()
    print("阶段 3：繁体 EPU B 检查")
    ep = collect_trad_epub()
    for path, ratio, text in ep:
        print("  %-40s 繁体 %.1f%%  %d 字" % (os.path.basename(path), ratio * 100, len(text)))
    manifest["trad_epub"] = len(ep)

    with open(os.path.join(BASE, "work", "trad_manifest.json"), "w",
              encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print()
    print("清单 -> work/trad_manifest.json")
    print("繁体原文 -> %s" % raw_dir)
    print("繁体镜像 -> %s" % os.path.join(OUT, "simp2trad"))


def time_stamp():
    import datetime
    return datetime.datetime.now().isoformat(timespec="seconds")


if __name__ == "__main__":
    main()
