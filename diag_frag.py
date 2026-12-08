# -*- coding: utf-8 -*-
"""诊断：底稿碎片的来源。

对比三层长度分布：
  L1  OCR 原始检测框文本长度        （OCR 粒度）
  L2  几何断句后的单元长度          （几何切分贡献）
  L3  最终成品句长                  （标点层贡献）

目标：定位「1-3 字碎片」到底来自 OCR 还是几何切分。
"""
import os, sys, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import make_final as M
import pagekind

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OCR_DIR = os.path.join(BASE, "ocr_cht")

def dist(c, total, label, upto=18):
    print("--- %s  (总计 %d, 加权均长 %.2f)" % (label, total,
          sum(k*v for k,v in c.items())/max(1,total)))
    for n in range(1, upto+1):
        if c.get(n):
            print("   %2d字 %7d  %5.1f%%" % (n, c[n], c[n]*100.0/total))
    big = sum(v for k,v in c.items() if k>upto)
    if big:
        print("   >%d字 %7d  %5.1f%%" % (upto, big, big*100.0/total))

def main():
    c_ocr = collections.Counter()
    c_base = collections.Counter()
    frag_pages = collections.Counter()      # 每页碎片占比 -> 页面分布
    n_page = 0
    total_ocr = total_base = 0

    base = json.load(open(os.path.join(BASE,"work","book_base.json"), encoding="utf-8"))
    base_by_p = {pg["p"]: pg for pg in base["pages"]}

    for p in range(1, 1320):
        cf = os.path.join(OCR_DIR, "p%04d.json" % p)
        if not os.path.exists(cf):
            continue
        d = json.load(open(cf, encoding="utf-8"))
        items = d.get("items", [])
        if not items:
            continue
        pg = base_by_p.get(p)
        if pg is None or pg["kind"] in ("title","toc","portrait"):
            continue
        n_page += 1
        for it in items:
            t = M.clean_text(it.get("text",""))
            if t:
                c_ocr[len(t)] += 1
                total_ocr += 1
        units = [u for u in pg["u"] if u]
        for u in units:
            c_base[len(u)] += 1
            total_base += 1
        frag = sum(1 for u in units if len(u) <= 3)
        frag_pages[p] = frag / max(1, len(units))

    print("散文页 %d 页" % n_page)
    dist(c_ocr, total_ocr, "L1 OCR 框文本长度")
    dist(c_base, total_base, "L2 几何断句后单元长度")

    # 碎片集中度
    vals = sorted(frag_pages.values())
    hi = [p for p,v in frag_pages.items() if v > 0.5]
    print("\n碎片率>50%% 的页: %d / %d  (%.1f%%)" % (len(hi), n_page, len(hi)*100.0/max(1,n_page)))
    print("碎片率中位数 %.3f  均值 %.3f" % (vals[len(vals)//2], sum(vals)/len(vals)))
    if hi[:15]:
        print("例页:", hi[:15])

    # 印刷体：碎片是否来自 OCR 单字框
    one = c_ocr.get(1,0)
    print("\nOCR 单字框 %d 个 (%.1f%% of OCR boxes)" % (one, one*100.0/max(1,total_ocr)))
    print("底稿 1 字单元 %d (%.1f%%)" % (c_base.get(1,0), c_base.get(1,0)*100.0/max(1,total_base)))

if __name__ == "__main__":
    main()
