# -*- coding: utf-8 -*-
"""**路径配置层** —— 让本仓库在任意机器 clone 后可复现。

为什么需要
----------
工程早期把 ``D:\\Program Files\\WorkBuddy\\bshtmp``（仓库根）和
``D:\\文稿夹\\新书``（数据根）写死在 84 个脚本里，别的机器 clone 下来
必然 `FileNotFoundError`。本模块是**唯一的路径真源**：所有根目录脚本
通过它取路径，别机只需设两个环境变量即可复现。

环境变量
--------
===================  ================================================
变量                 含义
===================  ================================================
TANCI_BASE           仓库根目录；默认 = 本文件所在目录（clone 到哪指到哪）
TANCI_DATA           数据根目录（扫描件 / OCR 原文 / 成品 txt）
TANCI_PYTHON         Python 解释器（qc_all_books.py 子进程调用用）
TANCI_DJVU           djvused.exe 完整路径
TANCI_MSYS           msys64 安装根
TANCI_MODELS         外部 OCR 模型目录（ocr_pipeline）
===================  ================================================

数据根默认回退顺序
------------------
1. 环境变量 ``TANCI_DATA``
2. 本机原始位置 ``D:\\文稿夹\\新书``（若存在 —— 保证本机行为完全不变）
3. ``<BASE>/data``（别机把数据放进仓库内 data/ 时）

机械替换约定
------------
被改造的脚本一律写成 ``import config_paths as _cfg``，路径写成
``_cfg.BASE`` / ``_cfg.NEWBOOK`` / ``_cfg.base(...)`` / ``_cfg.data(...)``。
"""
import os

# ---- 仓库根：默认取本文件所在目录，clone 后自动适配 ----
BASE = os.environ.get("TANCI_BASE") or os.path.dirname(os.path.abspath(__file__))

# ---- 数据根 ----
_env_data = os.environ.get("TANCI_DATA")
_local_data = r"D:\文稿夹\新书"
_repo_data = os.path.join(BASE, "data")

if _env_data:
    NEWBOOK = _env_data
elif os.path.isdir(_local_data):
    NEWBOOK = _local_data          # 本机：沿用原路径，行为不变
else:
    NEWBOOK = _repo_data           # 别机：仓库内 data/

# 兼容旧变量名（部分脚本用 OUTDIR / DEL / SRC 指代数据根，由各脚本自行赋值）
DATA = NEWBOOK


def base(*parts):
    """仓库根下的路径。"""
    return os.path.join(BASE, *parts) if parts else BASE


def data(*parts):
    """数据根下的路径。"""
    return os.path.join(NEWBOOK, *parts) if parts else NEWBOOK


# ---- 外部工具路径：可用环境变量覆盖，别机按需安装 ----
PY_EXE = os.environ.get("TANCI_PYTHON", r"D:\Python\Python314\python.exe")
DJVUSED = os.environ.get("TANCI_DJVU", r"D:\msys64\ucrt64\bin\djvused.exe")
MSYS = os.environ.get("TANCI_MSYS", r"D:\msys64")
OCR_HOME = os.environ.get("TANCI_OCR_HOME", r"D:\Program Files\WorkBuddy\ocr_pipeline")
OCR_MODELS = os.environ.get("TANCI_OCR_MODELS", os.path.join(OCR_HOME, "models"))


def report():
    """打印当前解析状态（不访问数据，纯字符串）。"""
    print("BASE       =", BASE, "(存在=%s)" % os.path.isdir(BASE))
    print("NEWBOOK    =", NEWBOOK, "(存在=%s)" % os.path.isdir(NEWBOOK))
    print("PY_EXE     =", PY_EXE, "(存在=%s)" % os.path.isfile(PY_EXE))
    print("DJVUSED    =", DJVUSED, "(存在=%s)" % os.path.isfile(DJVUSED))
    print("OCR_MODELS =", OCR_MODELS, "(存在=%s)" % os.path.isdir(OCR_MODELS))
    print()
    print("别机复现：设 TANCI_DATA 指向你的数据根，TANCI_BASE 一般不必设。")


if __name__ == "__main__":
    report()
