# -*- coding: utf-8 -*-
"""查看指定页的完整单元内容，判断回目标题行的真实分布。"""
import json, os, re, sys

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
RE_HUI = re.compile(r"第([0-9一二三四五六七八九十百零两]+)回")


def main():
    pages = json.load(open(os.path.join(BASE, "work", "book_base.json"),
                           encoding="utf-8"))["pages"]
    want = [int(x) for x in (sys.argv[1:] or ["12", "25", "35", "37", "49"])]
    for pg in pages:
        if pg["p"] not in want:
            continue
        u = pg["u"]
        print("=" * 76)
        print("p%d  kind=%s  单元数 %d" % (pg["p"], pg.get("kind"), len(u)))
        for i, t in enumerate(u[:14]):
            mark = " <<< 回号" if RE_HUI.match(t.strip()) else ""
            print("   %-4d %r%s" % (i, t[:38], mark))


if __name__ == "__main__":
    main()
