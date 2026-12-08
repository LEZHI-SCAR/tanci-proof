# -*- coding: utf-8 -*-
"""异体字规范化。

数据：variant_map.json（1120 条，来自 Unihan kSemanticVariant/kZVariant
      反向建表 + 明清校本命本语料护栏过滤）。

要点：
  1. Unihan 的 kSemanticVariant 语义是「本字 -> 变体」，
     建表时必须**反向**才是「变体 -> 本字」。
  2. 语料护栏：频次 >= 10 的常用字绝不作映射键，
     避免把正常字误改成生僻字。
  3. 链式替换：若 A->B 且 B->C，需迭代到不动点（最多 5 轮）。
  4. 生僻字判定：
       基本区 U+4E00-U+9FFF  -> 常用字区
       扩展A U+3400-U+4DBF   -> 生僻
       扩展B U+20000+        -> 生僻
     （早期版本误用 ord>=0x3400，把整个基本区判成生僻区，护栏全失效）
"""
import os, json

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
MAP_PATH = os.path.join(BASE, "variant_map.json")


def is_ext(ch):
    """CJK 扩展区（生僻字）判定。"""
    o = ord(ch)
    return 0x3400 <= o <= 0x4DBF or o >= 0x20000


class VariantFixer:
    def __init__(self, path=None):
        self.var = {}
        p = path or MAP_PATH
        if os.path.exists(p):
            try:
                self.var = json.load(open(p, encoding="utf-8"))
            except Exception:
                self.var = {}
        # 预处理链：var[a] = b
        self._resolve = {}

    def _target(self, ch, depth=0):
        if depth > 5:
            return ch
        nxt = self.var.get(ch)
        if nxt is None or nxt == ch:
            return ch
        return self._target(nxt, depth + 1)

    def apply(self, text):
        """把文本中的异体字替换为本字。"""
        if not self.var or not text:
            return text
        out = []
        for ch in text:
            t = self._resolve.get(ch)
            if t is None:
                t = self._target(ch)
                self._resolve[ch] = t
            out.append(t)
        return "".join(out)

    def count_ext(self, text):
        """统计扩展区生僻字数量（QA 用）。"""
        return sum(1 for ch in text if is_ext(ch))
