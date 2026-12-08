# -*- coding: utf-8 -*-
"""《天雨花》排印本目录页解析 v7 —— 版面序定号（最终版）

目录版式（p0004-p0007 = 卷一~卷四目次），竖排：
    每栏 = 一个回号 + 一副对联（上联 y≈385，下联 y≈785）。
    栏位 x 间距约 45-50px，容差 38px 可安全归栏。

**核心规则**：竖排从右往左读，故 栏位 x 降序 == 回号升序。
    卷一 13 栏 = 第 1..13 回
    卷二 16 栏 = 第 14..29 回
    卷三 16 栏 = 第 30..45 回
    卷四 16 栏 = 第 46..60 回

因此用「版面序」直接定号，不依赖 OCR 出的回号文本（后者常被
误识成 '间/同/闻' 甚至 '第一1八回' 这类混合数字）。
回号文本仅作**交叉校验**：若某栏 OCR 回号与版面序一致则记录为高置信。

回号误识修正：'第X间/同/闻' -> 回；'第四中间' -> 四十。
"""
import os
import config_paths as _cfg
import os, re, json, glob, collections

WORK = os.path.join(_cfg.BASE, r"books\tianyuhua_pai")
OCR = os.path.join(WORK, "ocr")
CN = "0-9一二三四五六七八九十百零两"
RE_HUI = re.compile(r"^第([%s]{1,5})(回|间|同|闻|囘|囬|中间|中同)$" % CN)
RE_JUAN = re.compile(r"^卷\s*([一二三四五六七八九十])\s*$")
RE_TOC_TITLE = re.compile(r"天雨花目")
X_TOL = 38

# 各卷回号区间（由栏数与版心卷次确定）
VOL_SPAN = {"一": (1, 13), "二": (14, 29), "三": (30, 45), "四": (46, 60)}


def cn2int(s):
    if s.isdigit():
        return int(s)
    d = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6,
         "七": 7, "八": 8, "九": 9}
    u = {"十": 10, "百": 100, "千": 1000}
    tot, num = 0, 0
    for ch in s:
        if ch in d:
            num = d[ch]
        elif ch in u:
            tot += (num or 1) * u[ch]
            num = 0
    return tot + num


def cn2str(n):
    d = "零一二三四五六七八九"
    if n < 10:
        return d[n]
    if n < 20:
        return "十" + (d[n % 10] if n % 10 else "")
    if n < 100:
        return d[n // 10] + "十" + (d[n % 10] if n % 10 else "")
    return str(n)


def hui_to_int(numtxt, tail):
    if tail in ("中间", "中同"):
        return cn2int(numtxt) * 10
    return cn2int(numtxt)


def detect_toc_pages():
    toc = []
    for f in sorted(glob.glob(os.path.join(OCR, "p*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        texts = [it["text"].strip() for it in d["items"]]
        if any(RE_JUAN.match(t) for t in texts) or any(RE_TOC_TITLE.search(t) for t in texts):
            toc.append(d["page"])
    return toc


def is_lian(t):
    t = t.strip()
    if not (3 <= len(t) <= 20):
        return False
    if RE_HUI.match(t):
        return False
    if re.search(r"[，。！？；：、]", t):
        return False
    return True


def rows_at(items, y_lo, y_hi, tol=16):
    sel = [it for it in items if y_lo <= it["y0"] <= y_hi and it["text"].strip()]
    sel.sort(key=lambda it: it["y0"])
    rows = []
    for it in sel:
        for r in rows:
            if abs(r[0]["y0"] - it["y0"]) <= tol:
                r.append(it)
                break
        else:
            rows.append([it])
    for r in rows:
        r.sort(key=lambda it: it["x0"])
    return rows


def parse(verbose=True):
    toc_pages = detect_toc_pages()
    table = {}
    conflicts = []

    for f in sorted(glob.glob(os.path.join(OCR, "p*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        pg = d["page"]
        if pg not in toc_pages:
            continue
        items = [it for it in d["items"] if it["text"].strip()]

        # --- 卷次：优先「卷X」标记，否则由目录页顺序推断 ---
        vol = None
        for it in items:
            m = RE_JUAN.match(it["text"].strip())
            if m:
                vol = m.group(1)
                break

        # --- 联句行 -> 栏位 ---
        lian_rows = []
        for y0 in range(300, 1000, 15):
            for r in rows_at(items, y0, y0 + 15):
                lian = [it for it in r if is_lian(it["text"])]
                if len(lian) >= 4:
                    lian_rows.append((y0, lian))
        if not lian_rows:
            continue
        best = max(lian_rows, key=lambda t: len(t[1]))
        cols = sorted(set(it["x0"] for it in best[1]))

        col_lian = collections.defaultdict(list)
        for y0, lian in lian_rows:
            for it in lian:
                c = min(cols, key=lambda cx: abs(cx - it["x0"]))
                if abs(c - it["x0"]) <= X_TOL:
                    col_lian[c].append(it)
        for c in col_lian:
            col_lian[c].sort(key=lambda it: it["y0"])

        # --- 回号原文（用于交叉校验）---
        col_raw = {}
        for it in items:
            t = it["text"].strip()
            if not (100 <= it["y0"] <= 320):
                continue
            m = RE_HUI.match(t)
            if not m:
                continue
            n = hui_to_int(m.group(1), m.group(2))
            if not n or not (1 <= n <= 60):
                continue
            c = min(cols, key=lambda cx: abs(cx - it["x0"]))
            if abs(c - it["x0"]) <= X_TOL:
                col_raw[c] = (n, t)

        col_sorted = sorted(cols, reverse=True)    # 右 -> 左 = 回号递增
        # --- 卷区间 ---
        if vol and vol in VOL_SPAN:
            lo, hi = VOL_SPAN[vol]
        else:
            # 无卷标记：用已有表的连续性推
            lo = max([t for t in table] + [0]) + 1
            hi = lo + len(col_sorted) - 1
        if len(col_sorted) != hi - lo + 1:
            conflicts.append("p%04d 栏数 %d 与卷区间 %d-%d 不符" %
                             (pg, len(col_sorted), lo, hi))

        # --- 版面序定号 ---
        for i, c in enumerate(col_sorted):
            n = lo + i
            if n > 60:
                break
            raw = col_raw.get(c)
            ok = (raw is not None and raw[0] == n)
            if raw is not None and not ok:
                conflicts.append("p%04d 栏#%d 版面序=%d OCR回号=%d(%s)"
                                 % (pg, i, n, raw[0], raw[1]))
            seen, uniq = set(), []
            for it in col_lian.get(c, []):
                t = it["text"].strip()
                if t not in seen:
                    seen.add(t)
                    uniq.append(t)
            if n in table:
                continue
            table[n] = {"lian": uniq, "vol": vol, "page": pg,
                        "raw": raw[1] if raw else "",
                        "raw_n": raw[0] if raw else None,
                        "verified": ok, "x": c}

    if verbose:
        print("目录页:", toc_pages)
        print("=== 目录回目表 %d 条 ===" % len(table))
        for n in sorted(table):
            t = table[n]
            mark = "✓" if t["verified"] else ("" if t["raw_n"] is None else "!")
            print("  %s 第%-4s回 卷%s  %s"
                  % (mark, cn2str(n), t["vol"] or "?", " | ".join(t["lian"]) or "(无)"))
        miss = [n for n in range(1, 61) if n not in table]
        print("\n缺:", miss)
        print("\n冲突 %d 条:" % len(conflicts))
        for c in conflicts[:30]:
            print("   ", c)

    json.dump({str(n): table[n] for n in table},
              open(os.path.join(WORK, "work", "toc_table.json"), "w",
                   encoding="utf-8"), ensure_ascii=False)
    if verbose:
        print("-> work/toc_table.json")
    return table


if __name__ == "__main__":
    parse()
