# -*- coding: utf-8 -*-
"""《新书》目录的**路径解析层**。

背景
----
目前 114 个脚本把 `D:\\文稿夹\\新书` 写死在代码里。若把
《繡像筆生花》的 txt / pdf 移进子目录（如 `新书/繡像筆生花/`），
这些脚本会集体失效。

解法
----
本模块提供**自动发现**：给定文件名或书名，在「新书」根目录及其
**所有一级子目录**中查找，返回第一个匹配项。查找结果做缓存。

因此：
* 移动文件到子目录 —— **不影响任何脚本**，只要在本模块跑一次刷新
* 新增书籍子目录 —— 自动纳入搜索范围

同时提供：
* `NEWBOOK`      新书根目录
* `BOOKS`        根目录下的一级子目录列表
* `find(name)`   按文件名精确查找（返回绝对路径或 None）
* `find_dir(name)` 按目录名查找
* `resolve(rel)` 解析「相对新书根」的路径；不存在则自动在子目录中搜同名文件
* `refresh()`    清缓存（移动文件后调用）

用法
----
    import paths
    PDF  = paths.find("繡像筆生花-邱心如.pdf")
    TXT  = paths.find("繡像筆生花-機械校對版.txt")
    OUT  = paths.out("繡像筆生花-機械校對版.txt")   # 输出到该书所在目录
"""
import config_paths as _cfg
import os
import glob

NEWBOOK = _cfg.NEWBOOK

# 书名 -> 子目录名（用于按书定位目录；空表示该书文件放在根目录）
BOOK_DIR_HINTS = {
    "筆生花": "繡像筆生花",
    "天雨花": "天雨花-陶贞怀",
    "榴花梦": "榴花梦-李桂玉",
    "玉钏缘": "玉钏缘",
    "再造天": "再造天-侯芝",
    "红楼梦": "红楼梦影-顾太清",
}

_cache = {}


def _root_dirs():
    """新书根目录 + 其一级子目录。"""
    dirs = [NEWBOOK]
    if os.path.isdir(NEWBOOK):
        for d in sorted(os.listdir(NEWBOOK)):
            p = os.path.join(NEWBOOK, d)
            if os.path.isdir(p):
                dirs.append(p)
    return dirs


def books():
    """返回 (子目录名, 绝对路径) 列表。"""
    out = []
    if os.path.isdir(NEWBOOK):
        for d in sorted(os.listdir(NEWBOOK)):
            p = os.path.join(NEWBOOK, d)
            if os.path.isdir(p):
                out.append((d, p))
    return out


def refresh():
    """清缓存（移动/新增文件后调用一次即可）。"""
    _cache.clear()
    return True


def find(name, must_exist=True):
    """按文件名在 新书根 + 全部一级子目录 中查找，返回绝对路径。

    先精确匹配，再做「去扩展名/去标记后缀」的宽松匹配。
    """
    key = ("find", name)
    if key in _cache:
        return _cache[key]
    res = None
    for d in _root_dirs():
        p = os.path.join(d, name)
        if os.path.exists(p):
            res = p
            break
    if res is None:
        # 宽松：忽略「（繁體）」等标记与扩展名差异
        stem = os.path.splitext(name)[0]
        for d in _root_dirs():
            for f in os.listdir(d):
                fs = os.path.splitext(f)[0]
                if fs == stem or fs.replace("（繁體）", "") == stem.replace("（繁體）", ""):
                    res = os.path.join(d, f)
                    break
            if res:
                break
    if res is None and not must_exist:
        res = os.path.join(NEWBOOK, name)
    _cache[key] = res
    return res


def find_dir(name):
    """按目录名查找，返回绝对路径或 None。"""
    key = ("dir", name)
    if key in _cache:
        return _cache[key]
    res = None
    for d, p in books():
        if d == name:
            res = p
            break
    if res is None:
        # 模糊：包含关系
        for d, p in books():
            if name in d or d in name:
                res = p
                break
    _cache[key] = res
    return res


def book_dir(book_key):
    """取某本书的所在目录（找不到则回落到新书根）。"""
    hint = BOOK_DIR_HINTS.get(book_key)
    if hint:
        p = find_dir(hint)
        if p:
            return p
    return NEWBOOK


def resolve(rel):
    """解析一个「相对新书根」的路径。

    - 若 `新书/rel` 存在 -> 返回它
    - 否则在所有子目录中搜同名文件 -> 返回找到的那个
    - 都没有 -> 返回 `新书/rel`（调用方自行处理不存在的情形）
    """
    direct = os.path.join(NEWBOOK, rel)
    if os.path.exists(direct):
        return direct
    fn = os.path.basename(rel)
    hit = find(fn)
    return hit if hit else direct


def out(name, book_key=None):
    """给输出文件用：若该书有独立子目录，写到子目录；否则写新书根。"""
    if book_key:
        return os.path.join(book_dir(book_key), name)
    # 若同名文件的既有位置在子目录里，则沿用之
    exist = find(name)
    if exist:
        return exist
    return os.path.join(NEWBOOK, name)


def report():
    """打印当前解析状态，便于人工核对。"""
    print("新书根: %s  (存在=%s)" % (NEWBOOK, os.path.isdir(NEWBOOK)))
    print()
    print("一级子目录 %d 个:" % len(books()))
    for d, p in books():
        n = len(os.listdir(p))
        print("  %-42s %4d 个文件" % (d, n))
    print()
    print("《筆生花》相关文件解析:")
    for f in ("繡像筆生花-邱心如.pdf", "繡像筆生花-全文整理.txt",
              "繡像筆生花-校对参照版.txt", "繡像筆生花-機械校對版.txt"):
        p = find(f)
        print("  %-34s -> %s" % (f, p if p else "未找到"))


if __name__ == "__main__":
    report()
