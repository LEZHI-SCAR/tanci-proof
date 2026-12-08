"""《繡像筆生花-機械校對版》全书生成器 v2。

用法：python build_book.py [起始页] [结束页] [输出路径]
默认：D:\\文稿夹\\新书\\繡像筆生花-機械校對版.txt

流程：
  1. 逐页读取 ocr_cht/*.json
  2. 按页面类型分流（题名 / 目录 / 绣像 / 正文）
  3. 正文页：几何留白断句 + 七言长单元再切 + 标点模型
  4. 异体字规范化（Unihan 反向映射 + 语料护栏）
  5. 回目号纠错（士→十 / 子→三 / 大→八 / 於→二 / 1→一）
  6. 韵散分离排版输出
  7. 生成 QA 报告
"""
import os, sys, json, time, re, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import numpy as np
import make_final as M
import pagekind
import longsplit

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = r"D:\文稿夹\新书"
OUTFILE = os.path.join(OUTDIR, "繡像筆生花-機械校對版.txt")
REPORT = os.path.join(BASE, "build_report.json")


def main():
    a = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    b = int(sys.argv[2]) if len(sys.argv) > 2 else 1319
    out = sys.argv[3] if len(sys.argv) > 3 else OUTFILE

    pp = M.PunctPredictor()
    fx = M.VariantFixer()
    print("标点模型: %s   异体表: %d 条" % ("OK" if pp.ok else "不可用", len(fx.var)))

    pages = []
    kinds = collections.Counter()
    len_dist = collections.Counter()
    punct_dist = collections.Counter()
    hui_list = []
    t0 = time.time()
    nchar = 0
    empty = 0

    for p in range(a, b + 1):
        r = M.process_page(p, pp, fx)
        if r is None:
            empty += 1
            continue
        if not r:
            empty += 1
            continue
        # 异体字规范化
        r = [(fx.apply(t), pu) for t, pu in r]
        # 统计
        for t, pu in r:
            len_dist[len(t)] += 1
            punct_dist[pu] += 1
            if re.match(r"^第[0-9一二三四五六七八九十百零两]+回", t):
                hui_list.append(t)
        pages.append((p, r))
        nchar += sum(len(t) for t, _ in r)
        if p % 100 == 0:
            el = time.time() - t0
            print("  p%d/%d  %.0fs  %d 字  eta %.1f min"
                  % (p, b, el, nchar, el / max(1, p - a + 1) * (b - p) / 60), flush=True)

    print("\n处理完成: %d 页, %d 字, 耗时 %.1f min" % (len(pages), nchar, (time.time() - t0) / 60))
    nlines = M.render_output(pages, out, "")
    print("输出 %d 行 -> %s" % (nlines, out))
    print("文件大小 %.0f KB" % (os.path.getsize(out) / 1024))

    # ---- QA 报告 ----
    hui_nums = []
    for h in hui_list:
        m = re.search(r"第([0-9一二三四五六七八九十百零两]+)回", h)
        if m:
            v = M.huifix.cn_to_int(m.group(1))
            if v:
                hui_nums.append(v)
    hui_nums.sort()
    dup = [x for x, c in collections.Counter(hui_nums).items() if c > 1]
    gaps = []
    for i in range(len(hui_nums) - 1):
        if hui_nums[i + 1] > hui_nums[i] + 1:
            gaps.append((hui_nums[i], hui_nums[i + 1]))

    # 标点分布
    tot_p = sum(punct_dist.values()) or 1
    rep = {
        "pages_processed": len(pages),
        "pages_empty": empty,
        "chars": nchar,
        "lines": nlines,
        "hui_count": len(hui_nums),
        "hui_min": hui_nums[0] if hui_nums else None,
        "hui_max": hui_nums[-1] if hui_nums else None,
        "hui_duplicated": dup,
        "hui_gaps": gaps[:40],
        "punct_dist": {k: v for k, v in punct_dist.most_common()},
        "len_dist": dict(sorted(len_dist.items())),
        "sec_min": round((time.time() - t0) / 60, 1),
    }
    json.dump(rep, open(REPORT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("\n===== QA =====")
    print("回目: %d 个, 范围 %s~%s" % (len(hui_nums), rep["hui_min"], rep["hui_max"]))
    print("重复回目号:", dup if dup else "无")
    print("缺号区间:", gaps[:20] if gaps else "无")
    print("标点分布:", {k: "%d(%.1f%%)" % (v, v / tot_p * 100) for k, v in punct_dist.most_common(6)})
    print("句长分布:", dict(sorted(len_dist.items())[:12]))
    print("报告已写出", REPORT)


if __name__ == "__main__":
    main()
