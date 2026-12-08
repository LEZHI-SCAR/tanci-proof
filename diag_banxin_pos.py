# -*- coding: utf-8 -*-
"""统计版心三元组在页首/页尾的实际位置分布，为修复 is_shumei_unit 提供依据。

版心三元组 = [书名款, 卷次, 回号]（页首）或 [回号, 卷次, 书名款]（页尾）
但 OCR 会把其中的字误识、混入杂字，导致形态匹配不稳。
本脚本统计：对每一页，正则能匹配到「第X回」的单元都在什么位置（距页尾几个），
以及它前后单元的形态，从而确定可靠的剔除窗口。
"""
import json, re, os, collections, sys

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
RE_HUI = re.compile(r"^第([0-9一二三四五六七八九十百零两]+)回")
RE_HUI_ANY = re.compile(r"第([0-9一二三四五六七八九十百零两]+)回")
RE_SHU = re.compile(r"(筆生花|生花|繡像|綉像)")
RE_JUAN = re.compile(r"捲|卷")


def main():
    pages = json.load(open(os.path.join(BASE, "work", "book_base.json"),
                           encoding="utf-8"))["pages"]
    # 统计：匹配到回号的单元，距页尾的距离分布
    dist_tail = collections.Counter()
    dist_head = collections.Counter()
    # 同一页出现多个回号行的情况
    multi = collections.Counter()
    shape_next = collections.Counter()
    for pg in pages:
        u = pg["u"]
        n = len(u)
        pos = [i for i, t in enumerate(u) if RE_HUI.match(t.strip())]
        multi[len(pos)] += 1
        for i in pos:
            dist_tail[n - 1 - i] += 1
            dist_head[i] += 1
            # 回号行之后的单元形态
            if i + 1 < n:
                nxt = u[i + 1].strip()
                if RE_SHU.search(nxt):
                    shape_next["书名款"] += 1
                elif RE_JUAN.search(nxt) or len(nxt) <= 3:
                    shape_next["卷次/短"] += 1
                else:
                    shape_next["其他(%d字)" % min(9, len(nxt))] += 1
    print("每页匹配到「第X回」起始单元的数量分布:")
    for k in sorted(multi):
        print("   %d 个: %d 页" % (k, multi[k]))
    print()
    print("回号单元距页尾的距离分布 (0=最后一个):")
    for k in sorted(dist_tail):
        if k <= 8:
            print("   距尾 %d: %d 次" % (k, dist_tail[k]))
    print("   更靠前的合计: %d" % sum(v for k, v in dist_tail.items() if k > 8))
    print()
    print("回号单元距页首的距离分布 (0=第一个):")
    for k in sorted(dist_head):
        if k <= 8:
            print("   距首 %d: %d 次" % (k, dist_head[k]))
    print("   更靠后的合计: %d" % sum(v for k, v in dist_head.items() if k > 8))
    print()
    print("回号行之后单元的形态:")
    for k, v in shape_next.most_common(12):
        print("   %-14s %d" % (k, v))

    # 抽样：页尾 6 个单元的实际内容
    print()
    print("=== 抽样：随机 12 页的页尾 6 单元 ===")
    import random
    random.seed(7)
    body = [pg for pg in pages if pg.get("kind") == "body"]
    for pg in random.sample(body, 12):
        u = pg["u"]
        n = len(u)
        tail = [(i, u[i].strip()[:24]) for i in range(max(0, n - 6), n)]
        print("  p%-5d n=%-4d %s" % (pg["p"], n, tail))


if __name__ == "__main__":
    main()
