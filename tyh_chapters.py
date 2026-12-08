# -*- coding: utf-8 -*-
"""《天雨花》排印本：回目结构抽取（阶段 2 章目）

版式实测（1934 标点排印本）
----------------------------
* 回目标题：位于页面**上部** y∈[130,270]，
    - A 式：`第X回` + 联句同行  （如「第二回丶杜夫人谯香逢寇」）
    - B 式：`第X回` 独占一行 + 下方 1~2 行联句（如 p0052「第四回 / 留春圜妒婦受辱 / 秋桂軒冤魂索命」）
* 书口回号：位于页面**中部** y∈[470,590]，且贴页极左(x<110)或极右(x>860)，
  是双栏书口（每页标当前回次），**不是**回目。
* 页码：页面底部 y>1080，原书页码（如「四三1」「一四八」）。
* 版心书名：y∈[250,320] 处的「天雨花」（左半）或「沃雨花」类误识（右半）。

用法：
    from tyh_chapters import extract
    chs = extract()          # -> {"chapters":[{n,title,page,page_end,lianju:[...]}, ...], ...}
"""
import os
import config_paths as _cfg
import os, re, json, glob, collections

WORK = os.path.join(_cfg.BASE, r"books\tianyuhua_pai")
OCR = os.path.join(WORK, "ocr")
OUT = os.path.join(WORK, "work", "chapters.json")

CN = "0-9一二三四五六七八九十百零两"
RE_ONLY = re.compile(r"^第([%s]{1,4})回$" % CN)
RE_HEAD = re.compile(r"^第([%s]{1,4})回[\s·、．.,\-—]*(.*)$" % CN)

# 版式带
Y_TITLE = (120, 280)      # 回目标题带
Y_KOU = (460, 600)        # 书口带
Y_BOTTOM = 1060           # 页码带
X_KOU_EDGE = 115          # 书口贴边阈值

# 非正文噪声
RE_PAGENO = re.compile(r"^[0-9０-９〇零一二三四五六七八九十百千]{1,6}[1lI|]?$")
RE_SHUMING = re.compile(r"^[沃汱氵氵天汄氵]{0,1}雨[花花]?$|^(天雨花|沃雨花|汙雨花|天气雨麗花)$")


def cn2int(s):
    s = s.strip()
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
        s = d[n // 10] + "十"
        return s + (d[n % 10] if n % 10 else "")
    return str(n)


def is_lianju(t):
    """联句行：短、无标点、非回号、非纯数字。"""
    t = t.strip()
    if len(t) < 4 or len(t) > 14:
        return False
    if RE_ONLY.match(t) or RE_PAGENO.match(t):
        return False
    if re.search(r"[，。！？；：]", t):
        return False
    return True


def load_pages():
    pages = {}
    for f in sorted(glob.glob(os.path.join(OCR, "p*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        pages[d["page"]] = sorted(d["items"], key=lambda it: (it["y0"], it["x0"]))
    return pages


def extract(verbose=True):
    pages = load_pages()
    chapters = []           # {n, title, lianju, page}
    kou_by_page = {}        # page -> (n, side)
    toc_pages = set()       # 目次页

    for pg in sorted(pages):
        items = pages[pg]
        # 目录页排除：p0004-p0007 是目次，回号密集但无正文，
        # 用「同页回号数 > 1」或「短行占比高」识别
        n_hui = sum(1 for it in items if RE_ONLY.match(it["text"].strip())
                     or RE_HEAD.match(it["text"].strip()))
        if n_hui >= 3:
            toc_pages.add(pg)
            continue
        # ---- 书口回号 ----
        for it in items:
            t = it["text"].strip()
            m = RE_ONLY.match(t)
            if not m:
                continue
            if not (Y_KOU[0] <= it["y0"] <= Y_KOU[1]):
                continue
            if it["x0"] > X_KOU_EDGE and it["x0"] < 860:
                continue
            n = cn2int(m.group(1))
            if not n or n > 60:
                continue
            side = "L" if it["x0"] <= X_KOU_EDGE else "R"
            kou_by_page[pg] = (n, side)
            break

        # ---- 回目标题 ----
        for i, it in enumerate(items):
            t = it["text"].strip()
            if not (Y_TITLE[0] <= it["y0"] <= Y_TITLE[1]):
                continue
            m = RE_ONLY.match(t)
            if m:
                n = cn2int(m.group(1))
                if not n or n > 60:
                    continue
                # B 式：同栏下方紧邻找联句（x 偏差 < 90px）
                # 前提：其上方同栏没有正文长行 -> 确为回首
                above = any(
                    abs(a["x0"] - it["x0"]) < 90
                    and a["y0"] < it["y0"]
                    and len(a["text"].strip()) > 18
                    for a in items)
                if above:
                    continue
                lian = []
                for j in range(i + 1, min(i + 10, len(items))):
                    it2 = items[j]
                    if it2["y0"] - it["y0"] > 340:
                        break
                    if abs(it2["x0"] - it["x0"]) >= 90:
                        break          # 跨栏
                    t2 = it2["text"].strip()
                    if is_lianju(t2):
                        lian.append(t2)
                    elif len(t2) > 18:
                        break
                chapters.append({"n": n, "title": t, "lianju": lian, "page": pg})
                continue
            m = RE_HEAD.match(t)
            if m:
                n = cn2int(m.group(1))
                if not n or n > 60:
                    continue
                rest = m.group(2).strip()
                chapters.append({"n": n, "title": t,
                                 "lianju": [rest] if rest else [], "page": pg})

    # ---- 按回号归并（同一回可能 OCR 拆成多行命中）----
    by_n = collections.OrderedDict()
    for c in chapters:
        by_n.setdefault(c["n"], []).append(c)
    merged = []
    for n in sorted(by_n):
        cs = by_n[n]
        # 优先 A 式（有联句同行），否则取页码最小者
        cs.sort(key=lambda c: (0 if len(c["title"]) > 4 else 1, c["page"]))
        head = cs[0]
        lian = list(head["lianju"])
        for c in cs[1:]:
            for x in c["lianju"]:
                if x not in lian:
                    lian.append(x)
        merged.append({"n": n, "title": head["title"], "lianju": lian,
                       "page": head["page"],
                       "all_pages": sorted(set(c["page"] for c in cs))})

    # ---- 用书口跳变补全回号范围 ----
    kou_seq = []
    for pg in sorted(kou_by_page):
        n, side = kou_by_page[pg]
        # 单调平滑：回号只应递增，误识（如「第11回」实为第二回）用邻域投票修正
        kou_seq.append((pg, n))
    # 平滑：若某页回号 < 前一页且两页间隔小，视作前缀漏识，用前后邻域众数
    sm = []
    for idx, (pg, n) in enumerate(kou_seq):
        lo = max(0, idx - 3)
        hi = min(len(kou_seq), idx + 4)
        neigh = [x[1] for x in kou_seq[lo:hi]]
        if sm and n < sm[-1][1]:
            # 候选：邻域中 >= sm[-1] 的最大值
            cands = [x for x in neigh if x >= sm[-1][1]]
            if cands:
                n = max(cands)
        sm.append((pg, n))
    # 再次取单调
    mono = []
    for pg, n in sm:
        if mono and n < mono[-1][1]:
            n = mono[-1][1]
        mono.append((pg, n))

    # 回 -> 页范围
    span = {}
    for idx, (pg, n) in enumerate(mono):
        if n not in span:
            span[n] = [pg, pg]
        span[n][1] = pg
    # 用回目所在页修正起始页
    for c in merged:
        s = span.setdefault(c["n"], [c["page"], c["page"]])
        s[0] = min(s[0], c["page"])
        s[1] = max(s[1], c["page"])

    for c in merged:
        s = span.get(c["n"], [c["page"], c["page"]])
        c["page_start"], c["page_end"] = s

    res = {"chapters": merged,
           "kou": {str(p): v for p, v in mono},
           "toc_pages": sorted(toc_pages),
           "n_pages": len(pages)}

    if verbose:
        print("=== 回目标题 %d 回 ===" % len(merged))
        for c in merged:
            print("  第%-3s回 p%04d-%-4d %s  联句:%s"
                  % (cn2str(c["n"]), c["page_start"], c["page_end"],
                     c["title"], " / ".join(c["lianju"])))
        ns = [c["n"] for c in merged]
        print("序号:", ns)
        print("缺:", [n for n in range(1, max(ns) + 1) if n not in ns])

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    if verbose:
        print("-> %s" % OUT)
    return res


if __name__ == "__main__":
    extract()
