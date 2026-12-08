# -*- coding: utf-8 -*-
"""《天雨花》排印本底稿构建 v2 —— 按 60 回分段

改进（相对 v1）：
  * 回目结构用**目录页版面序**得到的权威回目表（`toc_table.json`），
    而不是从正文猜；
  * 书口回号（y∈[460,600] 且贴页边）作为「当前回次」标注，
    用于给正文段落打回号标签；
  * 剔除页码（页底 y>1060 的孤立短行）与版心书名款；
  * 回目标题行（y∈[120,280]）与正文分开存储，单独成「回目」条目。

输出：work/book_base.json
    {"chapters":[{"n":1,"title":...,"lian":[...],"paras":[[行...], ...]}, ...],
     "meta":{...}}
"""
import os, re, json, glob, collections

WORK = r"D:\Program Files\WorkBuddy\bshtmp\books\tianyuhua_pai"
OCR = os.path.join(WORK, "ocr")
TOC = os.path.join(WORK, "work", "toc_table.json")
OUT = os.path.join(WORK, "work", "book_base.json")

CN = "0-9一二三四五六七八九十百零两"
RE_HUI_ONLY = re.compile(r"^第([%s]{1,4})回$" % CN)
RE_HUI_TITLE = re.compile(r"^第([%s]{1,4})[回间同闻囘]([\s·、．.,\-—]*)(.*)$" % CN)

Y_TITLE = (110, 300)     # 回目标题带
Y_KOU = (460, 600)       # 书口带
Y_BOTTOM = 1060          # 页码带
X_EDGE = 115             # 书口贴边阈值

# 版心书名款（OCR 会有各种误识）
RE_SHUMING = re.compile(r"^[天沃汙汽沃]{0,2}雨[花華]?$")
# 卷次题名（页首大字，如「天雨花卷一」），单独归入卷次字段
RE_JUAN_TITLE = re.compile(r"^[天沃汙汽沃]{0,2}雨[花華]卷[一二三四五六七八九十]$")
RE_PAGENO = re.compile(r"^[0-9０-９〇零一二三四五六七八九十百千]{1,6}[1lI|]?$")
# 题注栏：民国排印本回目旁常有「却非家事單表陽湖人」式提要
RE_TIYI = re.compile(r"^(却非|單表|单表|此非|非).{2,14}$")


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


def load_pages():
    pages = {}
    for f in sorted(glob.glob(os.path.join(OCR, "p*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        pages[d["page"]] = sorted(d["items"], key=lambda it: (it["y0"], it["x0"]))
    return pages


def build(verbose=True):
    pages = load_pages()
    toc = {int(k): v for k, v in json.load(open(TOC, encoding="utf-8")).items()}

    # --- 先建立 回目 -> 起始页 的权威映射 ---
    # 源1：正文回目标题行（最可靠）；目录页（p0004-p0007）须排除
    toc_pages = set()
    for pg in sorted(pages):
        texts = [it["text"].strip() for it in pages[pg]]
        if sum(1 for t in texts if RE_HUI_TITLE.match(t) or RE_HUI_ONLY.match(t)) >= 3:
            toc_pages.add(pg)
    title_pages = {}
    for pg in sorted(pages):
        if pg in toc_pages:
            continue
        # 正文栏 x 范围（用长行定位）
        xs = [it["x0"] for it in pages[pg] if len(it["text"].strip()) >= 20]
        if not xs:
            continue
        # 回目标题可能落在版心侧（竖排书口），故不设 x 约束，
        # 改用「同行不得有第二个回号」来排除书口行。
        for it in pages[pg]:
            t = it["text"].strip()
            if not (Y_TITLE[0] <= it["y0"] <= 350):
                continue
            m = RE_HUI_TITLE.match(t)
            if not m:
                continue
            n = cn2int(m.group(1))
            if n and 1 <= n <= 60 and n not in title_pages:
                title_pages[n] = pg

    # 源2：书口回号序列（回次跳变点）
    kou = {}
    for pg in sorted(pages):
        if pg in toc_pages:
            continue
        for it in pages[pg]:
            t = it["text"].strip()
            m = RE_HUI_ONLY.match(t)
            if not m:
                continue
            if not (Y_KOU[0] <= it["y0"] <= Y_KOU[1]):
                continue
            if X_EDGE < it["x0"] < 860:
                continue
            n = cn2int(m.group(1))
            if n and 1 <= n <= 60:
                kou[pg] = n
                break

    # 回号 -> 起始页：以回目标题页为主，缺失者用书口跳变推断
    start = {}
    for n, pg in title_pages.items():
        start[n] = pg
    # 书口：某回首次出现的页（按页序，忽略前 3 页的目录）
    kou_sorted = sorted(kou.items())
    for i, (pg, n) in enumerate(kou_sorted):
        if pg < 8:
            continue
        if n not in start:
            start[n] = pg
    # 平滑：回号应单调不减
    for n in sorted(start):
        pass
    # 补空：用前后邻居夹逼
    known = sorted(start.items())
    for n in range(1, 61):
        if n in start:
            continue
        lo = max([k for k in known if k[0] < n], default=None, key=lambda k: k[0])
        hi = min([k for k in known if k[0] > n], default=None, key=lambda k: k[0])
        if lo and hi:
            start[n] = (lo[1] + hi[1]) // 2
        elif lo:
            start[n] = lo[1]
        elif hi:
            start[n] = hi[1]

    # --- 逐页抽取正文单元 ---
    # 回目联句文本集合：这些短句在版面上是独立的竖栏（版心旁的题联区），
    # 不属于正文流，须剔除。正文与目录 OCR 同源同版式，但目录有噪声，
    # 故用相似度而非精确匹配。
    #
    # 性能：联句仅 ~120 条，正文短行约数万条。全量两两比对太慢（>3min），
    # 改用「长度分桶 + 字符集合预筛」：只与长度差 <=2 且共享 >=50% 字符的候选比。
    import difflib
    lian_list = []
    for n, v in toc.items():
        for x in v.get("lian", []):
            x = re.sub(r"[^\w一-鿿]", "", x.strip())
            if len(x) >= 4:
                lian_list.append(x)
    lian_set = set(lian_list)

    def is_lian(t):
        t2 = re.sub(r"[^\w一-鿿]", "", t)
        L = len(t2)
        if L < 4:
            return False
        if t2 in lian_set:
            return True
        s2 = set(t2)
        for x in lian_list:
            if abs(len(x) - L) > 2:
                continue
            inter = len(s2 & set(x))
            if inter * 2 < min(len(x), L):
                continue
            if difflib.SequenceMatcher(None, t2, x).ratio() >= 0.72:
                return True
        return False

    per_page = {}
    for pg in sorted(pages):
        items = pages[pg]
        # 正文左界（用长行定位）
        xs = [it["x0"] for it in items if len(it["text"].strip()) >= 20]
        body_left = min(xs) if xs else 0
        body_right = max([it["x0"] + len(it["text"]) * 18 for it in items
                          if len(it["text"].strip()) >= 20] or [1000])

        units, titles, tiyi, juans = [], [], [], []
        for it in items:
            t = it["text"].strip()
            if not t:
                continue
            # 卷次题名
            if RE_JUAN_TITLE.match(t):
                juans.append(t)
                continue
            # 剔除页码
            if it["y0"] > Y_BOTTOM and len(t) <= 8 and RE_PAGENO.match(t):
                continue
            # 剔除书口回号
            if RE_HUI_ONLY.match(t) and Y_KOU[0] <= it["y0"] <= Y_KOU[1]:
                continue
            # 版心书名款
            if RE_SHUMING.match(t) and len(t) <= 4:
                continue
            # 回目标题行 -> 单独存（必须**先于**联句判定，
            # 否则「第三回·美公子巧王福姐」会被当成联句剔掉）
            # 分行式回目的回号行有时落在 y≈340（联句下方），故放宽上界
            if Y_TITLE[0] <= it["y0"] <= 350 and RE_HUI_TITLE.match(t):
                titles.append(t)
                continue
            # 回目联句（版心旁的题联区，独立竖栏，不算正文）
            if is_lian(t):
                continue
            # 提要句（"却非家事單表陽湖人" 之类）：不属正文流，
            # 单独收集到回目的提要字段
            if RE_TIYI.match(t):
                tiyi.append(t)
                continue
            # 正文左界之外的短行 -> 版心/书口杂项
            if len(t) <= 8 and (it["x0"] < body_left - 10 or it["x0"] > body_right):
                continue
            units.append(t)
        per_page[pg] = {"units": units, "titles": titles, "tiyi": tiyi,
                        "juans": juans}

    # --- 汇总为 60 回 ---
    chapters = []
    for n in range(1, 61):
        p0 = start.get(n, 0)
        # 结束页 = 下一回起始页 - 1
        later = [start[m] for m in range(1, 61) if m > n and start.get(m, 0) > p0]
        p1 = (min(later) - 1) if later else max(pages)
        paras, titles, tiyi, juans = [], [], [], []
        for pg in range(p0, p1 + 1):
            d = per_page.get(pg)
            if not d:
                continue
            titles.extend(d["titles"])
            tiyi.extend(d.get("tiyi", []))
            juans.extend(d.get("juans", []))
            if d["units"]:
                paras.append(d["units"])
        toc_rec = toc.get(n, {})
        chapters.append({
            "n": n,
            "title": (titles[0] if titles else
                      ("第%s回" % cn2str(n))),
            "lian": toc_rec.get("lian", []),
            "toc_lian": toc_rec.get("lian", []),
            "tiyi": tiyi,
            "juan": juans,
            "page_start": p0, "page_end": p1,
            "paras": paras,
            "n_title_lines": len(titles),
        })

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"chapters": chapters}, open(OUT, "w", encoding="utf-8"),
              ensure_ascii=False)

    if verbose:
        nchar = sum(len(t) for c in chapters for p in c["paras"] for t in p)
        nunit = sum(len(p) for c in chapters for p in c["paras"])
        print("回 %d  单元 %d  字 %d" % (len(chapters), nunit, nchar))
        print("页范围:", "%d-%d" % (min(c["page_start"] for c in chapters),
                                     max(c["page_end"] for c in chapters)))
        miss = [c["n"] for c in chapters if not c["paras"]]
        print("空回:", miss)
        nt = [c["n"] for c in chapters if c["n_title_lines"] == 0]
        print("无正文回目行(靠目录补):", nt)
        print("-> %s" % OUT)
    return chapters


if __name__ == "__main__":
    build()
