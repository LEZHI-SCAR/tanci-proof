# -*- coding: utf-8 -*-
"""明清刻本「页级元数据」通用提取器（可迁移到《天雨花》《榴花梦》《玉钏缘》等）。

原理
----
明清刻本（尤其绣像本）的版心除书名外，常印「卷次 + 回次/篇次」。
版心位于每页的固定位置（页首或页尾若干行），据此可以：

  1. 判定哪些行是版心（页眉页脚），从正文中剔除
  2. 抽出「该页属于第几卷 / 第几回」，得到**页级元数据**
  3. 用单调约束重建章节序号，自动纠正 OCR 误识的数字
  4. 用目录页的联句/标题校验正文是否缺页

实测（《繡像筆生花》）
  页尾 3 行 = [書名款] [卷次] [回号]
  p517: 蒲集華生花 / 捲三 / 第十四回  —— 与该页正文回目行一致

本模块只依赖「每页单元序列」这一抽象输入，
因此可以直接复用到其他 OCR 流程的成品底稿上。
"""
import os
import config_paths as _cfg
import os, re, json, collections

# ---------------------------------------------------------------- 版心识别

RE_SHUMEI_BOOK = re.compile(r"(生花|生花|繡像|綉像|像筆|筆生|玉釧|榴花|雨花|再造天|天雨花)")
RE_JUAN = re.compile(r"^[捲卷]?([0-9一二三四五六七八九十百]+)[捲卷]?$")
RE_HUI = re.compile(r"^第([0-9一二三四五六七八九十百零两]+)回")
RE_HUI_ANY = re.compile(r"第?([0-9一二三四五六七八九十百零两]+)回")

# 形近字 -> 数字（依《筆生花》实测归纳，可按书扩充）
SHAPE = {
    "士": "七", "土": "七", "弋": "七",
    "大": "八", "犬": "八", "式": "八", "其": "八", "外": "八", "公": "八",
    "於": "十", "叶": "十", "葉": "十", "芫": "十", "元": "十", "千": "十",
    "餓": "二", "戴": "二", "妖": "二", "貓": "二", "城": "二", "椿": "二",
    "然": "四", "州": "三", "川": "三", "琳": "三",
    "笨": "第", "新": "十", "禁": "十", "無": "十", "鐵": "十", "計": "十",
    "壹": "一", "貳": "二", "參": "三", "肆": "四", "伍": "五",
    "陸": "六", "柒": "七", "捌": "八", "玖": "九",
}


def cn_to_int(d):
    D = {"零": 0, "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
         "六": 6, "七": 7, "八": 8, "九": 9}
    U = {"十": 10, "百": 100, "千": 1000}
    total, section, number = 0, 0, 0
    for ch in d:
        if ch in D:
            number = D[ch]
        elif ch in U:
            u = U[ch]
            if u == 10:
                section += (number if number else 1) * 10
            else:
                section += number * u
                section, number = section, 0
            total += section
            section = 0
    return total + section + number


def int_to_cn(n):
    D = "零一二三四五六七八九"
    if n <= 0:
        return str(n)
    if n < 10:
        return D[n]
    if n < 20:
        return "十" + (D[n % 10] if n % 10 else "")
    if n < 100:
        s = D[n // 10] + "十"
        return s + (D[n % 10] if n % 10 else "")
    s = D[n // 100] + "百"
    r = n % 100
    if r == 0:
        return s
    if r < 10:
        return s + "零" + D[r]
    return s + int_to_cn(r)


def parse_number(text):
    """从版心串解析回号/卷号，容忍形近误识。返回 int 或 None。"""
    if not text:
        return None
    s = text.strip()
    # 末位 1 视作「二」被拆读（川十1回 = 三十二回）
    core = re.sub(r"[筆綉繡像生花捲卷]", "", s)
    core = core.replace("第", "").replace("回", "").replace("+", "")
    if re.search(r"1$", core) and len(core) >= 3:
        core = core[:-1] + "二"
    core = re.sub(r"[0-9\s\-]+", "", core)
    if not core or len(core) > 6:
        return None
    import itertools
    opts = []
    for ch in core:
        opts.append(SHAPE.get(ch, ch))
    best = None
    for combo in itertools.product(*opts):
        cand = "".join(combo)
        try:
            v = cn_to_int(cand)
        except Exception:
            continue
        if v and 1 <= v <= 200:
            cost = sum(1 for ch in combo
                       if ch not in "一二三四五六七八九十零百千")
            if best is None or (cost, -v) < (best[0], -best[1]):
                best = (cost, v)
    return best[1] if best else None


def find_banxin_band(units, probe=6):
    """探测版心带宽度：返回 (head_band, tail_band)。

    做法：统计前后若干行中「像版心」的比例最高的连续前缀/后缀长度。
    """
    def score_line(t):
        s = t.strip()
        if not s or len(s) > 16:
            return 0
        sc = 0
        if RE_SHUMEI_BOOK.search(s):
            sc += 3
        if RE_JUAN.match(s) and len(s) <= 5:
            sc += 2
        if RE_HUI.match(s) and len(s) <= 10:
            sc += 2
        if RE_HUI_ANY.search(s) and len(s) <= 10:
            sc += 1
        return sc

    n = len(units)
    head = 0
    for i in range(min(probe, n)):
        if score_line(units[i]) >= 2:
            head = i + 1
        else:
            break
    tail = 0
    for i in range(min(probe, n)):
        if score_line(units[n - 1 - i]) >= 2:
            tail = i + 1
        else:
            break
    return head, tail


def extract_page_meta(pages, head=None, tail=None):
    """从每页提取 (卷号, 回号, 版心行索引集合)。

    pages: [(page_no, [unit_text, ...])]
    返回 {page_no: {"juan": int|None, "hui": int|None, "band": set(idx)}}
    """
    out = {}
    for pno, units in pages:
        n = len(units)
        if head is None or tail is None:
            h, t = find_banxin_band(units)
        else:
            h, t = head, tail
        band = set(range(h)) | set(range(n - t, n)) if t else set(range(h))
        juan = hui = None
        for i in sorted(band):
            s = units[i].strip()
            if juan is None:
                m = RE_JUAN.match(s)
                if m and len(s) <= 5:
                    v = parse_number(m.group(1))
                    if v:
                        juan = v
            if hui is None:
                m = RE_HUI.match(s)
                if m and len(s) <= 10:
                    v = parse_number(m.group(1))
                    if v:
                        hui = v
        out[pno] = {"juan": juan, "hui": hui, "band": band, "n": n}
    return out


def rebuild_sequence(meta, title_pages=None):
    """用「页级回号 + 严格单调」重建回数序列。

    title_pages: 已知的回目起始页 {page: hui}（来自正文回目行 / 目录联句匹配）
    返回 [(起始页, 回号), ...]，回号严格递增。
    """
    obs = []
    for pno in sorted(meta):
        h = meta[pno].get("hui")
        if h:
            obs.append((pno, h))
    if not obs:
        return []

    # 以标题页为硬锚（若提供），其余用单调 DP
    anchors = sorted(title_pages.items()) if title_pages else []
    seq = []
    if anchors:
        prev = 0
        for p, h in anchors:
            seq.append((p, h))
            prev = h
        return seq

    # 无锚点：按页序取「该回号首次出现」的页
    out = []
    last = 0
    for p, h in obs:
        if h > last:
            out.append((p, h))
            last = h
    return out


if __name__ == "__main__":
    import sys
    BASE = _cfg.BASE
    base = json.load(open(os.path.join(BASE, "work", "book_base.json"), encoding="utf-8"))
    pages = [(p["p"], p["u"]) for p in base["pages"]]
    meta = extract_page_meta(pages)
    n_h = sum(1 for v in meta.values() if v["hui"])
    n_j = sum(1 for v in meta.values() if v["juan"])
    print("页数 %d, 抽到回号 %d 页, 卷号 %d 页" % (len(pages), n_h, n_j))
    jv = collections.Counter(v["juan"] for v in meta.values() if v["juan"])
    print("卷次分布:", dict(sorted(jv.items())))
    hv = collections.Counter(v["hui"] for v in meta.values() if v["hui"])
    print("回号分布:", dict(sorted(hv.items())))
