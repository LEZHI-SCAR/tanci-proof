# -*- coding: utf-8 -*-
"""《榴花梦》誊印影印本 OCR txt 结构勘查。"""
import re
import glob
import os
import collections

TENG = r"D:\文稿夹\新书\榴花梦-李桂玉\誊印全本"
# 注意：必须加 re.M —— 否则 ^ 只匹配字符串首、$ 只匹配串尾，
# re.split 后整份文件被当成一页。
PAGE = re.compile(r"^=+\s*第\s*(\d+)\s*页\s*=+\s*$", re.M)
HAN = re.compile(r"[一-鿿]")
# 誊印本 OCR txt 用 **CRLF** 行尾，必须先归一化，否则 split() 后
# 页标记行尾部残留 '\r'，正则匹配不到 -> 全文被当成一页。
NL = re.compile(r"\r\n|\r|\n")


def main():
    fs = sorted(glob.glob(os.path.join(TENG, "*.txt")),
                key=lambda p: (len(os.path.basename(p)), os.path.basename(p)))
    print("文件 %d 个" % len(fs))
    # 分类：正文册 vs 附册
    main_files = [f for f in fs if "附册" not in os.path.basename(f)]
    aux_files = [f for f in fs if "附册" in os.path.basename(f)]
    print("正文册 %d，附册 %d" % (len(main_files), len(aux_files)))

    # 看第一册的结构
    p = main_files[0]
    s = open(p, encoding="utf-8", errors="replace").read()
    s = NL.sub("\n", s)
    segs = PAGE.split(s)
    print("\n=== %s ===" % os.path.basename(p))
    print("段数 %d" % len(segs))
    shown = 0
    for i in range(1, len(segs), 2):
        body = segs[i + 1]
        ls = [l.strip() for l in body.split("\n") if l.strip()]
        if len(ls) >= 18:
            print("--- 页 %s，共 %d 行 ---" % (segs[i], len(ls)))
            for l in ls[:26]:
                print("  |%s|" % l)
            shown += 1
            if shown >= 2:
                break

    # 全量：行长度分布（正文册）
    print("\n=== 全量正文册统计 ===")
    npage = 0
    nempty = 0
    linecnt = collections.Counter()
    han = 0
    for p in main_files:
        s = NL.sub("\n", open(p, encoding="utf-8", errors="replace").read())
        parts = PAGE.split(s)
        for i in range(1, len(parts), 2):
            npage += 1
            ls = [l.strip() for l in parts[i + 1].split("\n") if l.strip()]
            if not ls or (len(ls) == 1 and "无识别文字" in ls[0]):
                nempty += 1
                continue
            for l in ls:
                n = len(HAN.findall(l))
                han += n
                linecnt[n] += 1
    print("正文册页数 %d（空/绣像页 %d）汉字 %d" % (npage, nempty, han))
    print("行长度分布（字: 行数）top20:")
    for k, v in sorted(linecnt.items())[:20]:
        print("   %3d : %7d" % (k, v))
    print("   ...  >20 : %d" % sum(v for k, v in linecnt.items() if k > 20))


if __name__ == "__main__":
    main()
