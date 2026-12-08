"""《繡像筆生花-機械校對版》全書生成器。

用法：python build_final.py [起始页] [结束页]
输出：D:\\文稿夹\\新书\\繡像筆生花-機械校對版.txt
"""
import os, sys, json, time, re
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import numpy as np
import make_final as M

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = r"D:\文稿夹\新书"
OUTFILE = os.path.join(OUTDIR, "繡像筆生花-機械校對版.txt")


def main():
    a = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    b = int(sys.argv[2]) if len(sys.argv) > 2 else 1319
    out = sys.argv[3] if len(sys.argv) > 3 else OUTFILE

    pp = M.PunctPredictor()
    fx = M.VariantFixer()
    print(f"标点模型: {'OK' if pp.ok else '不可用(退化为规则)'}   异体表 {len(fx.var)} 条")

    pages = []
    t0 = time.time()
    nchar = 0
    for p in range(a, b + 1):
        r = M.process_page(p, pp, fx)
        if r is None:
            continue
        if not r:
            continue
        # 异体字规范化
        r = [(fx.apply(t), pu) for t, pu in r]
        pages.append((p, r))
        nchar += sum(len(t) for t, _ in r)
        if p % 100 == 0:
            el = time.time() - t0
            print(f"  p{p}/{b}  {el:.0f}s  累计 {nchar} 字  "
                  f"eta {el/(p-a+1)*(b-p)/60:.1f}min", flush=True)
    print(f"\n处理完成: {len(pages)} 页, {nchar} 字, 耗时 {(time.time()-t0)/60:.1f} min")
    nlines = M.render_output(pages, out, "")
    print(f"输出 {nlines} 行 -> {out}")
    print(f"文件大小 {os.path.getsize(out)/1024:.0f} KB")


if __name__ == "__main__":
    main()
