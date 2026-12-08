# -*- coding: utf-8 -*-
"""导出权威化后的回目行明细（含页号），用于人工核对。"""
import json, os, re, sys

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
import hui_authority

RE_HUI = re.compile(r"第([0-9一二三四五六七八九十百零两]+)回")


def main():
    pages = json.load(open(os.path.join(BASE, "work", "book_base.json"),
                           encoding="utf-8"))["pages"]
    inp = [(pg["p"], [(t, "") for t in pg["u"]]) for pg in pages]
    out = hui_authority.process(inp, drop_shumei=True)
    print()
    print("=== 权威化后的回目行 ===")
    prev = 0
    for pno, units in out:
        for text, pu in units:
            s = text.strip()
            m = RE_HUI.match(s)
            if m:
                v = hui_authority.cn_to_int(m.group(1))
                flag = "" if v > prev else "  <<< 逆序!"
                print("  p%-5d 第%-3d回 %r%s" % (pno, v, s[:26], flag))
                prev = v


if __name__ == "__main__":
    main()
