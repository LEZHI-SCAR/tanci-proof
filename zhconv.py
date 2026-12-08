# -*- coding: utf-8 -*-
"""Windows 内置简->繁转换（LCMapStringEx / LCMAP_TRADITIONAL_CHINESE）。

用途：让《全文整理》（简体 OCR）与《機械校對版》（繁体 OCR）的文本可以
      直接做字符级比对，从而精确定位每一回的回目联句。
"""
import ctypes, ctypes.wintypes as wt

LCMAP_TRADITIONAL_CHINESE = 0x04000000
LCMAP_SIMPLIFIED_CHINESE = 0x02000000
LOCALE_NAME = "zh-CN"

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.LCMapStringEx.argtypes = [wt.LPCWSTR, wt.DWORD, wt.LPCWSTR, ctypes.c_int,
                                wt.LPWSTR, ctypes.c_int, ctypes.c_void_p,
                                ctypes.c_void_p, wt.LPARAM]
_k32.LCMapStringEx.restype = ctypes.c_int


def to_traditional(s: str) -> str:
    if not s:
        return s
    n = len(s) + 16
    buf = ctypes.create_unicode_buffer(n)
    r = _k32.LCMapStringEx(LOCALE_NAME, LCMAP_TRADITIONAL_CHINESE, s, len(s),
                           buf, n, None, None, 0)
    if r <= 0:
        raise ctypes.WinError(ctypes.get_last_error())
    return buf[:r]


def to_simplified(s: str) -> str:
    if not s:
        return s
    n = len(s) + 16
    buf = ctypes.create_unicode_buffer(n)
    r = _k32.LCMapStringEx(LOCALE_NAME, LCMAP_SIMPLIFIED_CHINESE, s, len(s),
                           buf, n, None, None, 0)
    if r <= 0:
        raise ctypes.WinError(ctypes.get_last_error())
    return buf[:r]


if __name__ == "__main__":
    for t in ["威神明瑶宫丽秀微萝兆阁留芳",
              "第二十四回　怜弱质代呈黄贤妻因言",
              "善周旋权充爱女奇作合暗易新",
              "张太后　郑氏"]:
        print(t, "->", to_traditional(t))
