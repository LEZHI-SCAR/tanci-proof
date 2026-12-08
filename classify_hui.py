# -*- coding: utf-8 -*-
"""区分底稿里的**真回目**与**版心回号** —— 用成品行号反查。

关键：底稿每页版心都印当前回次（如 p0037 u[1]「第一回」），真回目则是
正文里独立成行的「第X回」。二者在底稿 unit 序列中的位置不同：
  版心 -> 靠近页首(u 小) 或 页尾(u 接近末)
  真回目 -> 页面中部，且其前后是正文

做法：把每个回号 unit 通过字符流锚点换算到成品行号，
看该成品行是不是**独立的回号行**（整行只有回号）。
"""
import os, sys, re, json, bisect, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from zhconv import to_simplified
import paths

BA = os.path.join(BASE, "work", "book_base.json")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
CN = "零一二三四五六七八九"
RE_HUI_ANY = re.compile(r"[第][0-9一二三四五六七八九十百零兩两吉丗廿卅元尺允外式大公其兮丸弍弎弌]{1,5}[回]")
RE_STANDALONE = re.compile(r"^\s*第[0-9一二三四五六七八九十百零兩两]{1,5}回\s*$")


def main():
    d = json.load(open(BA, encoding="utf-8"))
    flow = []
    for pg in d["pages"]:
        for i, u in enumerate(pg["u"]):
            h = to_simplified("".join(HAN.findall(u)))
            if h:
                flow.append((pg["p"], i, h))

    anchors = json.load(open(os.path.join(BASE, "work", "bsf_flow_anchors.json"),
                             encoding="utf-8"))
    xs = [a["bflow"] for a in anchors]
    ys = [a["oline"] for a in anchors]

    def f2l(fk):
        if fk <= xs[0]:
            return ys[0]
        if fk >= xs[-1]:
            return ys[-1]
        i = bisect.bisect_left(xs, fk)
        x0, x1 = xs[i - 1], xs[i]
        y0, y1 = ys[i - 1], ys[i]
        if x1 == x0:
            return y1
        return y0 + (fk - x0) * (y1 - y0) / float(x1 - x0)

    target = paths.find("繡像筆生花-機械校對版.txt")
    lines = open(target, encoding="utf-8").read().split("\n")
    han_line = ["".join(HAN.findall(x)) for x in lines]

    # 回号 unit 清单
    rows = []
    for k, (p, i, h) in enumerate(flow):
        if "回" not in h:
            continue
        m = RE_HUI_ANY.search(h)
        if not m:
            continue
        # 该页 unit 总数（判断是否靠近页首/页尾）
        rows.append((k, p, i, h, m.group(0)))

    # 按页统计 unit 数
    per_page = collections.Counter(p for p, i, h in flow)

    print()
    print("=" * 100)
    print("回号 unit -> 成品行（判断真回目 vs 版心）")
    print("=" * 100)
    real = []
    for k, p, i, h, mt in rows:
        n = per_page[p]
        pos = "首" if i <= 2 else ("尾" if i >= n - 3 else "中")
        ln = int(round(f2l(k)))
        prod = lines[ln - 1].strip() if 0 < ln <= len(lines) else ""
        standalone = bool(RE_STANDALONE.match(prod))
        flag = "真回目" if standalone else ""
        if standalone:
            real.append((p, i, ln, mt, prod))
        print("  p%04d u[%3d/%3d %s] 回号=%-9s -> 行%-7d %-8s %s"
              % (p, i, n, pos, mt, ln, "独立行" if standalone else "混排", prod[:40]))

    print()
    print("真回目（成品中独立成行的回号）%d 个" % len(real))
    for p, i, ln, mt, prod in real:
        print("   p%04d u[%3d] 行%-7d %s" % (p, i, ln, prod))

    json.dump([{"p": p, "ui": i, "line": ln, "hui": mt, "prod": prod}
               for p, i, ln, mt, prod in real],
              open(os.path.join(BASE, "work", "bsf_real_hui_final.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print()
    print("已写 work/bsf_real_hui_final.json")


if __name__ == "__main__":
    main()
