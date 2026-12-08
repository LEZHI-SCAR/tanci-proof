# -*- coding: utf-8 -*-
"""《繡像筆生花-機械校對版》全书生成器 v3。

管线：
  1. 逐页读取 ocr_cht/*.json（繁体 OCR 结果，1319 页）
  2. 页面类型分流：题名 / 目录 / 绣像 / 正文
  3. 正文页：几何留白断句（阈值固定 20px，见 diag_geom.py 实测）
  4. 异体字规范化（Unihan 反向映射 + 语料护栏，1120 条）
  5. 标点：神经网络 v2（字符级 BiLSTM + 前句标点通道）
  6. 回目号全局校正（严格递增 + 连续约束，DP）
  7. 韵散分离排版输出
  8. QA 报告

用法：python build_book3.py [起始页] [结束页] [输出路径]
"""
import os, sys, json, time, re, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import numpy as np
import make_final as M
import pagekind
import longsplit
import huifix
import nn_infer
from variantfix import VariantFixer

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = r"D:\文稿夹\新书"
OUTFILE = os.path.join(OUTDIR, "繡像筆生花-機械校對版.txt")
REPORT = os.path.join(BASE, "logs", "build_report.json")
MIDFILE = os.path.join(BASE, "work", "book_units.json")

# 几何留白阈值（字内 2-8px / 句间 41-60px 双峰，取中间值）
GEO_THRESH = 20


def split_units_thr(strip, text, thr=GEO_THRESH):
    """固定阈值版的几何断句（替代原 Otsu 自适应）。"""
    if strip.shape[1] >= strip.shape[0]:
        prof = (strip < 150).sum(axis=0)
    else:
        prof = (strip < 150).sum(axis=1)
    runs = M.ink_runs(prof)
    if len(runs) < 2:
        return [(text, len(text))]
    gaps = [runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)]
    bounds = []
    st = 0
    for i, g in enumerate(gaps):
        if g >= thr:
            bounds.append((st, i + 1))
            st = i + 1
    bounds.append((st, len(runs)))
    chars = [c for c in text if not c.isspace()]
    n = len(chars)
    if n == 0:
        return []
    total_w = runs[-1][1] - runs[0][0]
    pitch = total_w / n
    n_run = len(runs)
    INF = float("inf")
    f = np.full((n + 1, n_run + 1), INF)
    bk = np.zeros((n + 1, n_run + 1), dtype=np.int32)
    f[0, 0] = 0.0
    for i in range(n):
        for j in range(n_run):
            if f[i, j] == INF:
                continue
            for k in range(1, 4):
                jj = j + k
                if jj > n_run:
                    break
                w = runs[jj - 1][1] - runs[j][0]
                c = f[i, j] + (w / pitch - 1.0) ** 2
                if c < f[i + 1, jj]:
                    f[i + 1, jj] = c
                    bk[i + 1, jj] = j
    best_j, best_v = n_run, INF
    for j in range(n_run + 1):
        if f[n, j] < best_v:
            best_v, best_j = f[n, j], j
    if best_v == INF:
        sizes = [b - a for a, b in bounds]
        tot = sum(sizes) or 1
        out, pos = [], 0
        for i, s in enumerate(sizes):
            if i == len(bounds) - 1:
                out.append("".join(chars[pos:])); pos = n
            else:
                cnt = max(1, int(round(n * s / tot)))
                out.append("".join(chars[pos:pos + cnt])); pos += cnt
        return [(u, len(u)) for u in out if u]
    seg = [None] * n
    j = best_j
    for i in range(n, 0, -1):
        pj = int(bk[i, j])
        seg[i - 1] = (pj, j)
        j = pj
    out = []
    for (a, b) in bounds:
        buf = [chars[i] for i in range(n)
               if seg[i][0] is not None and seg[i][0] < b and seg[i][1] > a]
        t = "".join(buf)
        if t:
            out.append((t, len(t)))
    return out


def process_page(pno, predictor, fixer):
    """处理一页，返回 [(文本, 标点)]。"""
    cf = os.path.join(M.OCR_DIR, "p%04d.json" % pno)
    if not os.path.exists(cf):
        return None
    d = json.load(open(cf, encoding="utf-8"))
    items = d.get("items", [])
    if not items:
        return []
    rot = M.PageRenderer.get(pno)
    H, W = rot.shape
    k = M.WORK_SCALE / M.CONF_SCALE
    ordered = M.order_columns(items, d.get("W", 0), d.get("H", 0))
    kind = pagekind.classify_page(items)

    if kind == "title":
        out = []
        for it in ordered:
            t = M.clean_text(it.get("text", ""))
            if t:
                out.append((t, ""))
        return out

    if kind == "toc":
        toc = pagekind.build_toc(ordered)
        out = []
        for hui, segs in toc:
            if hui:
                out.append((hui, ""))
            for s in segs:
                out.append((s, ""))
        return out

    if kind == "portrait":
        return pagekind.merge_portrait(items)

    # ---------- 正文页 ----------
    units = []
    for it in ordered:
        text = M.clean_text(it.get("text", ""))
        if not text:
            continue
        x0 = max(0, int(it["rx0"] * k)); x1 = min(W, int(it["rx1"] * k))
        y0 = max(0, int(it["ry0"] * k)); y1 = min(H, int(it["ry1"] * k))
        if x1 - x0 < 20 or y1 - y0 < 5:
            units.append((text, len(text)))
            continue
        strip = rot[y0:y1, x0:x1]
        units.extend(split_units_thr(strip, text))
    if not units:
        return []

    # 异体字规范化（标点前做，因为异体表针对汉字）
    units = [(fixer.apply(t), n) for t, n in units]

    # 标点：神经网络
    if predictor is not None and predictor.ok:
        labeled = predictor.predict_units([(t, "") for t, _ in units])
    else:
        labeled = [(t, "。") for t, _ in units]

    # 长单元按七言再切
    labeled = longsplit.refine_long_units(labeled, predictor)
    return labeled


def main():
    a = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    b = int(sys.argv[2]) if len(sys.argv) > 2 else 1319
    out = sys.argv[3] if len(sys.argv) > 3 else OUTFILE

    predictor = nn_infer.NNPredictor()
    fixer = VariantFixer()
    print("标点模型: %s | 异体表 %d 条" % ("OK" if predictor.ok else "不可用", len(fixer.var)))

    pages = []
    kinds = collections.Counter()
    len_dist = collections.Counter()
    punct_dist = collections.Counter()
    t0 = time.time()
    nchar = 0
    empty = 0

    for p in range(a, b + 1):
        r = process_page(p, predictor, fixer)
        if r is None or not r:
            empty += 1
            continue
        for t, pu in r:
            len_dist[len(t)] += 1
            punct_dist[pu] += 1
        pages.append((p, r))
        nchar += sum(len(t) for t, _ in r)
        if p % 100 == 0:
            el = time.time() - t0
            print("  p%d/%d  %.0fs  %d 字  eta %.1f min"
                  % (p, b, el, nchar, el / max(1, p - a + 1) * (b - p) / 60), flush=True)

    print("\n处理完成: %d 页, %d 字, 耗时 %.1f min"
          % (len(pages), nchar, (time.time() - t0) / 60))

    # ---- 回目号全局校正 ----
    pages = fix_hui_globally(pages)

    nlines = M.render_output(pages, out, "")
    print("输出 %d 行 -> %s" % (nlines, out))

    # ---- QA ----
    hui_nums = []
    for _, r in pages:
        for t, _ in r:
            m = re.match(r"^第([0-9一二三四五六七八九十百零两]+)回", t)
            if m:
                v = huifix.cn_to_int(m.group(1))
                if v:
                    hui_nums.append(v)
    hui_nums.sort()
    dup = [x for x, c in collections.Counter(hui_nums).items() if c > 1]
    gaps = [(hui_nums[i], hui_nums[i + 1]) for i in range(len(hui_nums) - 1)
            if hui_nums[i + 1] > hui_nums[i] + 1]
    tot_p = sum(punct_dist.values()) or 1
    rep = {
        "pages_processed": len(pages), "pages_empty": empty,
        "chars": nchar, "lines": nlines,
        "hui_count": len(hui_nums),
        "hui_min": hui_nums[0] if hui_nums else None,
        "hui_max": hui_nums[-1] if hui_nums else None,
        "hui_duplicated": dup, "hui_gaps": gaps[:40],
        "punct_dist": {k: v for k, v in punct_dist.most_common()},
        "len_dist": {str(k): v for k, v in sorted(len_dist.items())},
        "sec_min": round((time.time() - t0) / 60, 1),
    }
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    json.dump(rep, open(REPORT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump([[p, r] for p, r in pages], open(MIDFILE, "w", encoding="utf-8"),
              ensure_ascii=False)

    print("\n===== QA =====")
    print("回目: %d 个, 范围 %s~%s" % (len(hui_nums), rep["hui_min"], rep["hui_max"]))
    print("重复回目号:", dup if dup else "无")
    print("缺号区间:", gaps[:20] if gaps else "无")
    print("标点分布:", {k: "%d(%.1f%%)" % (v, v / tot_p * 100)
                          for k, v in punct_dist.most_common(6)})
    print("句长分布:", dict(sorted(len_dist.items())[:12]))
    print("报告:", REPORT)


def fix_hui_globally(pages):
    """用全书严格递增 + 连续约束，校正回目号。"""
    import huiseq
    hits = huiseq.collect(pages)
    if not hits:
        return pages
    res = huiseq.dp_correct(hits)
    if not res:
        return pages
    changes, seq = res
    # 回写
    by_page = {}
    for (idx, newv) in changes:
        pno, ui, pos, orig, digits, val = hits[idx]
        by_page.setdefault(pno, []).append((ui, pos, newv))
    out = []
    for pno, units in pages:
        if pno not in by_page:
            out.append((pno, units)); continue
        new_units = []
        edits = by_page[pno]
        # 同页同单元可能有多个回目
        ei = 0
        for ui, (text, pu) in enumerate(units):
            while ei < len(edits) and edits[ei][0] < ui:
                ei += 1
            mine = [e for e in edits if e[0] == ui]
            if not mine:
                new_units.append((text, pu)); continue
            # 逐个替换（从后往前替换以免位置错乱）
            t = text
            for _, pos, newv in sorted(mine, key=lambda x: -x[1]):
                m = huiseq.RE_HUI.search(t, pos)
                if m and m.start() == pos:
                    t = t[:pos] + ("第%s回" % huifix.int_to_cn(newv)) + t[m.end():]
            new_units.append((t, pu))
        out.append((pno, new_units))
    nch = len(changes)
    print("回目号校正: %d 处被改写" % nch)
    for idx, newv in changes[:12]:
        pno, ui, pos, orig, digits, val = hits[idx]
        print("   p%-4d %s -> %s" % (pno, orig, "第%s回" % huifix.int_to_cn(newv)))
    return out


if __name__ == "__main__":
    main()
