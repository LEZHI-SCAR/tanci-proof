# -*- coding: utf-8 -*-
"""**《天雨花》清刻本底稿构建器**（参校侧 = 誊印侧）。

输入：books/tianyuhua_jie/ocr/p%04d.json（刻本 OCR 产物，每页若干「栏」）
      页 → 源 djvu 的映射来自 books/tianyuhua_jie/ocr_log.jsonl 的 `src` 字段。

产出：work/tyh_jie_base.json
      {"pages": [{"vol": 回号(1-based，按 djvu 文件序), "g": 全局页号,
                  "pi": 册内页序, "units": [[栏文本, ...], ...]}, ...]}
      —— 单元 = **栏**（竖排栏自上而下的整栏文本），栏序 = **x 降序**（竖排右起）。

★ 行序口径（E-61 复核）
  竖排刻本：页内栏从右往左 ⇒ 栏序 = ox **降序**；
  栏内字序 = OCR 输出的顺序（切字时按「切出字格 → 横向重排 → 送 rec」，
  已保证与原栏自上而下一致，见《通用校对工具链》§6.4/§6.5）。
  ⇒ 与《榴花梦》的教训一致：**x 聚类定栏、栏内 cy 升序**，
  这里因为 OCR 已是「整栏一段」，只需栏间按 x 降序。

用法（环境 A，纯读文件）：
  D:/Python/Python314/python.exe build_tyh_jie_base.py
"""
import argparse
import collections
import json
import os
import re
import sys

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
JIE = os.path.join(BASE, "books", "tianyuhua_jie")
WORK = os.path.join(BASE, "work")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


def page_src_map(log_path):
    """全局页号 → 源 djvu 文件名（取日志里最后一次记录）。"""
    m = {}
    if not os.path.exists(log_path):
        return m
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            if "p" in d and "src" in d:
                m[int(d["p"])] = d["src"]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocr", default=os.path.join(JIE, "ocr"))
    ap.add_argument("--log", default=os.path.join(JIE, "ocr_log.jsonl"))
    ap.add_argument("--out", default=os.path.join(WORK, "tyh_jie_base.json"))
    ap.add_argument("--report", default=os.path.join(BASE, "logs", "tyh_jie_base_report.json"))
    a = ap.parse_args()

    srcmap = page_src_map(a.log)
    files = sorted(glob_pages(a.ocr))
    if not files:
        print("★ 没有刻本 OCR 产物：%s" % a.ocr)
        return 2
    print("刻本 OCR 页 %d" % len(files))

    # 源文件序 → 卷号：**重算页数**（确定性；新版日志未写 src 字段）
    src_order = []
    src_range = {}
    try:
        import book_registry as REG
        spec = REG.build_registry()[0][0]
        src = REG.DjvuSource(spec)
        g0 = 0
        for f in src.list_files():
            n = src.count_pages(f)
            src_order.append(f)
            src_range[f] = (g0 + 1, g0 + n)     # 该文件占的全局页区间
            g0 += n
    except Exception as e:
        print("★ 页数重算失败（回退用日志 src）：%r" % (e,))
        for p in files:
            s = srcmap.get(int(os.path.basename(p)[1:5]), "")
            if s and s not in src_order:
                src_order.append(s)
    src_vol = {s: i + 1 for i, s in enumerate(src_order)}

    def vol_of_page(g):
        for s, (a, b) in src_range.items():
            if a <= g <= b:
                return src_vol.get(s, 0)
        # 回退：用日志里的 src
        for s, v in src_vol.items():
            pass
        return 0

    # ★ 剔除 CADAL「回区间」文件（与按回文件**内容重复**）：
    #   天雨花刻本共 36 个 djvu = 30 个「按回」+ 6 个「CADAL 回区间」（第 5-6、7-8、
    #   10-11、18-19、27-28、29-30 回）⇒ 后者是**同一内容的另一个扫描源**。
    skip_src = set(s for s in src_order if "CADAL" in os.path.basename(s))
    n_skip = 0

    pages = []
    per_vol = collections.Counter()
    n_units = n_han = n_col = 0
    empty_pages = 0
    for p in files:
        g = int(os.path.basename(p)[1:5])
        d = json.load(open(p, encoding="utf-8"))
        items = [it for it in d.get("items", []) if HAN.findall(it.get("text", ""))]
        # 栏序 = x 降序（竖排右起）
        items.sort(key=lambda it: -float(it.get("ox", 0)))
        units = []
        for it in items:
            t = "".join(HAN.findall(it.get("text", "")))
            if t:
                units.append(t)
        if not units:
            empty_pages += 1
            continue
        # 页 → 源文件（按重算的页区间；日志里新版未写 src ⇒ 不能靠日志）
        s = ""
        for _fn, (_a, _b) in src_range.items():
            if _a <= g <= _b:
                s = _fn
                break
        if not s:
            s = srcmap.get(g, "")
        if s in skip_src:
            n_skip += 1
            continue
        vol = vol_of_page(g)
        per_vol[vol] += 1
        n_units += len(units)
        n_han += sum(len(u) for u in units)
        n_col += len(items)
        pages.append({"vol": vol, "g": g, "src": s, "units": units})

    # 册内页序
    cnt = collections.Counter()
    for p in pages:
        cnt[p["vol"]] += 1
        p["pi"] = cnt[p["vol"]] - 1

    print("底稿：%d 页（含字）/ %d 栏 / %d 汉字｜空页 %d"
          % (len(pages), n_units, n_han, empty_pages))
    print("各回页数：%s" % dict(sorted(per_vol.items())))

    json.dump({"pages": pages}, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    rep = {"n_pages": len(pages), "n_units": n_units, "n_han": n_han,
           "n_skipped_dup_src": n_skip,
           "n_cols_total": n_col, "empty_pages": empty_pages,
           "per_vol": dict(sorted(per_vol.items())), "n_vols": len(per_vol)}
    json.dump(rep, open(a.report, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("  -> %s" % a.out)
    print("  -> %s" % a.report)
    return 0


def glob_pages(d):
    import glob
    return glob.glob(os.path.join(d, "p*.json"))


if __name__ == "__main__":
    sys.exit(main())
