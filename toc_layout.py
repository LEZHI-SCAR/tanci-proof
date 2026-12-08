# -*- coding: utf-8 -*-
"""排印本目录页解析 —— 通用模块（《天雨花》验证）

原理
----
明清小说的近现代排印本，卷首通常附「目次」，把全书的回目与联句
排成若干**竖排栏**。每栏结构固定：

    ┌ 回号（第X回）
    ├ 上联（七言）
    └ 下联（七言）

竖排从右往左读，故 **栏位 x 降序 == 回号升序**。
这是目录页最重要、也最稳的一条结构约束：

* 回号文本本身常被 OCR 误识（「回」→「间/同/闻」，
  「第四十回」→「第四中间」，甚至「第二十八回」→「第一1八回」），
  不可靠；
* 而「栏数」与「x 序」是版面几何量，不受 OCR 影响。

因此：只要确定每卷的回号区间，就能用版面序把全部回号一次定准，
再用 OCR 出的回号做交叉校验（一致则高置信，不一致则记录冲突）。

实测（《天雨花》1934 排印本）
--------------------------
    卷一 13 栏 = 第 1..13 回
    卷二 16 栏 = 第 14..29 回
    卷三 16 栏 = 第 30..45 回
    卷四 16 栏 = 第 46..60 回
    -> 60 回全部恢复，唯一「冲突」恰是已知 OCR 误识，
       且该栏联句与正文回目标题完全吻合，交叉验证通过。

用法
----
    from toc_layout import TocParser
    p = TocParser(ocr_dir)
    table = p.parse(vol_spans={"一": (1, 13), "二": (14, 29),
                               "三": (30, 45), "四": (46, 60)})
    # table: {回号(int): {"lian": [上联, 下联], "vol":..., "page":...,
    #                      "raw": OCR回号原文, "verified": bool}}
"""
import os
import config_paths as _cfg
import os, re, json, glob, collections

CN = "0-9一二三四五六七八九十百零两"

# 回号：容许「回/间/同/闻/囘/囬」；并容许「中间」这种
#        「十」被误识成「中」的形态（如 第四中间 = 第四十回）
RE_HUI = re.compile(r"^第([%s]{1,5})(回|间|同|闻|囘|囬|中间|中同)$" % CN)
# 卷次：排印本上「卷 二」常带空格
RE_JUAN = re.compile(r"^卷\s*([一二三四五六七八九十])\s*$")
# 目录页标题，如「天雨花目錄」（OCR 常把「錄」识成「鳅」「錬」等）
RE_TOC_TITLE = re.compile(r"目[錄录錬鍊鳅]|目次|目录|目鉻")

X_TOL = 38          # 栏位 x 归并容差
Y_TITLE_LO, Y_TITLE_HI = 100, 320      # 回号行 y 带
Y_LIAN_LO, Y_LIAN_HI = 300, 1000       # 联句行 y 带


def cn2int(s):
    """中文数字转 int（覆盖到千，含阿拉伯数字）。"""
    if not s:
        return 0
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
    """回号 OCR 误识修正。"""
    if tail in ("中间", "中同"):
        # 「中」是「十」的误识：第四中间 -> 第四十回
        return cn2int(numtxt) * 10
    return cn2int(numtxt)


def is_lianju(t):
    """联句行：短、无标点、非回号、非纯数字。"""
    t = t.strip()
    if not (3 <= len(t) <= 20):
        return False
    if RE_HUI.match(t):
        return False
    if re.search(r"[，。！？；：、]", t):
        return False
    return True


def rows_at(items, y_lo, y_hi, tol=16):
    """把 y∈[y_lo,y_hi] 的条目按行聚类（目录是竖排，但检测框是横条）。"""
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


class TocParser(object):
    """排印本目录页 -> 回目表。"""

    def __init__(self, ocr_dir):
        self.ocr_dir = ocr_dir

    # -- 载入 ------------------------------------------------------------
    def load(self):
        self.pages = {}
        for f in sorted(glob.glob(os.path.join(self.ocr_dir, "p*.json"))):
            d = json.load(open(f, encoding="utf-8"))
            self.pages[d["page"]] = d["items"]
        return self.pages

    def detect_toc_pages(self):
        toc = []
        for pg in sorted(self.pages):
            texts = [it["text"].strip() for it in self.pages[pg]]
            if any(RE_JUAN.match(t) for t in texts):
                toc.append(pg)
            elif any(RE_TOC_TITLE.search(t) for t in texts):
                toc.append(pg)
            elif sum(1 for t in texts if RE_HUI.match(t)) >= 3:
                toc.append(pg)
        return toc

    # -- 主流程 ----------------------------------------------------------
    def parse(self, vol_spans=None, verbose=True):
        """vol_spans: {"一": (1,13), ...} 各卷的回号区间。
        未给出的卷按「接续上一卷」推断。"""
        if not hasattr(self, "pages"):
            self.load()
        vol_spans = vol_spans or {}
        toc_pages = self.detect_toc_pages()
        table = {}
        conflicts = []

        for pg in toc_pages:
            items = [it for it in self.pages[pg] if it["text"].strip()]

            vol = None
            for it in items:
                m = RE_JUAN.match(it["text"].strip())
                if m:
                    vol = m.group(1)
                    break

            # 联句行 -> 栏位
            lian_rows = []
            for y0 in range(Y_LIAN_LO, Y_LIAN_HI, 15):
                for r in rows_at(items, y0, y0 + 15):
                    lian = [it for it in r if is_lianju(it["text"])]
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

            # 回号原文（交叉校验用）
            col_raw = {}
            for it in items:
                if not (Y_TITLE_LO <= it["y0"] <= Y_TITLE_HI):
                    continue
                m = RE_HUI.match(it["text"].strip())
                if not m:
                    continue
                n = hui_to_int(m.group(1), m.group(2))
                if not n or not (1 <= n <= 120):
                    continue
                c = min(cols, key=lambda cx: abs(cx - it["x0"]))
                if abs(c - it["x0"]) <= X_TOL:
                    col_raw[c] = (n, it["text"].strip())

            col_sorted = sorted(cols, reverse=True)   # 右 -> 左 = 回号递增

            # 卷区间
            if vol and vol in vol_spans:
                lo, hi = vol_spans[vol]
            else:
                # 无卷标记：按目录页顺序接续上一卷
                lo = max(list(table) + [0]) + 1
                hi = lo + len(col_sorted) - 1

            for i, c in enumerate(col_sorted):
                n = lo + i
                if n > 120:
                    break
                raw = col_raw.get(c)
                ok = (raw is not None and raw[0] == n)
                if raw is not None and not ok:
                    conflicts.append("p%04d 栏#%d 版面序=%d OCR=%d(%s)"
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
            self.report(table, conflicts, toc_pages)
        return table, conflicts

    def report(self, table, conflicts, toc_pages):
        print("目录页:", toc_pages)
        print("=== 目录回目表 %d 条 ===" % len(table))
        for n in sorted(table):
            t = table[n]
            mark = "✓" if t["verified"] else ("!" if t["raw_n"] else " ")
            print("  %s 第%-4s回 卷%s  %s"
                  % (mark, cn2str(n), t["vol"] or "?",
                     " | ".join(t["lian"]) or "(无)"))
        miss = [n for n in range(1, max(table) + 1) if n not in table]
        print("\n缺:", miss)
        print("冲突 %d 条:" % len(conflicts))
        for c in conflicts[:30]:
            print("   ", c)

    def save(self, table, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump({str(n): table[n] for n in table},
                  open(path, "w", encoding="utf-8"), ensure_ascii=False)
        return path


if __name__ == "__main__":
    import sys
    d = sys.argv[1] if len(sys.argv) > 1 else \
        os.path.join(_cfg.BASE, r"books\tianyuhua_pai\ocr")
    out = sys.argv[2] if len(sys.argv) > 2 else \
        os.path.join(_cfg.BASE, r"books\tianyuhua_pai\work\toc_table.json")
    p = TocParser(d)
    tbl, _ = p.parse(vol_spans={"一": (1, 13), "二": (14, 29),
                                 "三": (30, 45), "四": (46, 60)})
    p.save(tbl, out)
    print("-> %s" % out)
