# -*- coding: utf-8 -*-
"""《天雨花》《再造天》双版本对照体检。

结构与《榴花梦》完全同构：
  * 标点排印本（民国本 / 道光本）-> **句界权威源**（自带标点）
  * 刻本 / 石印本 OCR            -> **目标域**（要校对的输入）

要回答
------
  1. 两个版本的规模、回目划分
  2. 标点本的句界密度与体裁（是否仍是 7 字弹词）
  3. 两版是否为同一底本（多重集 + 回目标题锚点，不依赖连续匹配）
"""
import os, re, glob, collections, sys

NEWBOOK = r"D:\文稿夹\新书"
HAN = re.compile(r"[一-鿿]")
PAGE_SEP = re.compile(r"^=+\s*第\s*(\d+)\s*页\s*=+$")


def han(s):
    return "".join(HAN.findall(s))


def load(p):
    return open(p, encoding="utf-8", errors="replace").read()


def jacc(a, b):
    A, B = set(a), set(b)
    return len(A & B) / max(1, len(A | B))


def cover(src, dst):
    cs, cd = collections.Counter(src), collections.Counter(dst)
    return sum(min(v, cd.get(k, 0)) for k, v in cs.items()) / max(1, len(src))


def body_lines(path):
    """去掉页标记行与「无识别文字」，保留正文行。"""
    out = []
    for l in load(path).split("\n"):
        s = l.strip()
        if not s or PAGE_SEP.match(s) or s == "无识别文字":
            continue
        out.append(s)
    return out


def hui_titles(lines):
    """回目行：'第X回' 开头（可带标题）。"""
    out = []
    for l in lines:
        m = re.match(r"^第([0-9一二三四五六七八九十百零兩两]+)回[\s　]*(.{0,12})$", l)
        if m:
            out.append((m.group(1), m.group(2).strip()))
    return out


def punct_profile(text):
    sents = [x for x in re.split(r"[，。？！；：、]", text) if x.strip()]
    lens = [len(HAN.findall(x)) for x in sents]
    c = collections.Counter(lens)
    n = len(lens)
    return n, (sum(lens) / n if n else 0), c


def report(tag, d):
    fs = sorted(glob.glob(os.path.join(d, "*.txt")))
    print("\n=== %s ===  %d 个 txt" % (tag, len(fs)))
    tot = 0
    alltext = []
    hui_all = []
    for f in fs:
        s = load(f)
        h = han(s)
        tot += len(h)
        alltext.append(h)
        ls = [l.strip() for l in s.split("\n")
              if l.strip() and not PAGE_SEP.match(l.strip())
              and l.strip() != "无识别文字"]
        hui_all.extend(hui_titles(ls))
        print("   %-52s %7d 字" % (os.path.basename(f)[:52], len(h)))
    text = "".join(alltext)
    punc = collections.Counter(c for c in text if c in "，。？！；：、")
    print("   合计 %d 字   标点分布 %s" % (tot, dict(punc.most_common(8))))
    n, avg, cl = punct_profile(text)
    print("   句数 %d  句均 %.2f  7字句占比 %.2f%%  句界密度 %.2f%%"
          % (n, avg, 100.0 * cl[7] / max(1, n),
             100.0 * sum(punc.values()) / max(1, tot)))
    print("   回目行 %d 条  前 5: %s" % (len(hui_all), [t[1][:12] for t in hui_all[:5]]))
    return text, hui_all


def main():
    jobs = [
        ("天雨花 · 民国标点排印本",
         os.path.join(NEWBOOK, "天雨花-陶贞怀", "民国二十三年(1934)标点排印本")),
        ("天雨花 · 同治刻本(CADAL)",
         os.path.join(NEWBOOK, "天雨花-陶贞怀", "清同治六年(1867)纬文堂刻本")),
        ("再造天 · CADAL 道光本",
         os.path.join(NEWBOOK, "再造天-侯芝", "CADAL香叶阁刊本（道光本）")),
        ("再造天 · NLC 绘图本",
         os.path.join(NEWBOOK, "再造天-侯芝", "NLC锦章书局石印本（绘图本）")),
    ]
    out = {}
    for tag, d in jobs:
        if not os.path.isdir(d):
            print("\n[跳过] %s 不存在" % d)
            continue
        out[tag] = report(tag, d)

    pairs = [("天雨花 · 民国标点排印本", "天雨花 · 同治刻本(CADAL)"),
             ("再造天 · CADAL 道光本", "再造天 · NLC 绘图本")]
    for a, b in pairs:
        if a not in out or b not in out:
            continue
        ta, ha = out[a]
        tb, hb = out[b]
        print("\n--- 对照: %s  vs  %s ---" % (a, b))
        print("   字符集 Jaccard        %.4f" % jacc(ta, tb))
        print("   多重集覆盖 A->B       %.4f" % cover(ta, tb))
        print("   多重集覆盖 B->A       %.4f" % cover(tb, ta))
        sa = set(x[1] for x in ha if x[1])
        sb = set(x[1] for x in hb if x[1])
        if sa or sb:
            print("   回目标题集合 Jaccard   %.4f  (A %d 条 / B %d 条)"
                  % (jacc(sa, sb), len(sa), len(sb)))
            hit = sum(1 for t in sa if any(t[:4] in x for x in sb))
            print("   回目标题(>=4字)命中 A->B: %d / %d" % (hit, len(sa)))


if __name__ == "__main__":
    main()
