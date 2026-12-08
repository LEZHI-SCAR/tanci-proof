"""页面类型识别与差异化处理。

原书版面有多种，混用「留白断句」会出错：
  1. 题名页 / 封面  —— 竖排大字，标题与副标题间距大，按留白会切碎「筆生花」
  2. 目录页        —— 双栏回目表，每栏列出多个「第N回 + 回目」，
                      必须按「第N回」切分，不能按留白
  3. 回目页        —— 「第九回」独立成行 + 回目联句
  4. 正文页        —— 韵散混排，按留白断句（主路径）

识别依据（全部来自 OCR 文本与框几何，不依赖固定页码）：
  - 目录页：整页文本里「第N回」出现 >= 4 次，且平均每框字数 < 30
  - 题名页：整页文本含「筆生花」且字总数 < 200
  - 正文页：其余
"""
import re
import huifix

RE_HUI = re.compile(r"第[0-9一二三四五六七八九十百零两]+回")
RE_HUI_HEAD = re.compile(r"^第[0-9一二三四五六七八九十百零两]+回")
RE_TITLE = re.compile(r"繡像|筆生花")
# 清洗用：与 make_final.clean_text 保持一致
_NOISE = set("_~－-⊥|/\\<>[]{}*#@^`'\"|·．.～…﹏＿—～ ")


def _norm(s):
    return "".join(ch for ch in s if ch not in _NOISE)


def classify_page(items):
    """返回 'title' | 'toc' | 'portrait' | 'body'。"""
    texts = [it.get("text", "") for it in items]
    allt = "".join(texts)
    n_hui = len(RE_HUI.findall(allt))
    total = sum(len(t) for t in texts)
    if total == 0:
        return "body"

    # ---- 绣像页：条目少、每条 2-6 字、且存在「同行成对」 ----
    # （绣像页也会带「筆生花圖像」书名款，故必须先于 title 判定）
    if len(items) <= 8 and total <= 60:
        lens = [len(_norm(t)) for t in texts]
        if lens and all(1 <= x <= 6 for x in lens):
            rows = 0
            spans = sorted((it["rx0"], it["rx1"]) for it in items)
            for i, (a0, a1) in enumerate(spans):
                if not any(b0 <= a0 <= b1 and a1 <= b1 + 30 and j != i
                           for j, (b0, b1) in enumerate(spans)):
                    rows += 1
            if rows < len(items):
                return "portrait"

    # 题名页：字少 + 含书名标志（先清洗掉·等噪声再匹配）
    if total < 260 and RE_TITLE.search(_norm(allt)):
        return "title"
    # 目录页：回目密集 + 每框字数少
    if n_hui >= 4 and total / max(1, len(items)) < 30:
        return "toc"
    return "body"


def merge_portrait(items):
    """绣像页：按「行」（rx 重叠）分行，行内按 ry 升序（原文右起）排列。

    绣像页版式：图像 + 图像两侧的人名题签，同一行左右各一组。
    「筆生花圖像」是书名款（版心），单独成行，不与人名混排。
    输出 [(行文本, "")]，行内用「，」分隔。
    """
    title_items = []
    name_items = []
    for it in items:
        t = _norm(it.get("text", ""))
        if not t:
            continue
        if RE_TITLE.search(t):
            title_items.append(it)
        else:
            name_items.append(it)

    rows = []
    for it in name_items:
        placed = False
        for r in rows:
            # rx 区间真正重叠 => 同一行
            if not (it["rx1"] < r["x0"] or it["rx0"] > r["x1"]):
                r["x0"] = min(r["x0"], it["rx0"])
                r["x1"] = max(r["x1"], it["rx1"])
                r["items"].append(it)
                placed = True
                break
        if not placed:
            rows.append({"x0": it["rx0"], "x1": it["rx1"], "items": [it]})

    out = []
    for r in sorted(rows, key=lambda r: (r["x0"] + r["x1"]) / 2):
        # 行内：原文右起 -> ry 小的在前
        its = sorted(r["items"], key=lambda it: it["ry0"])
        txt = "，".join(_norm(it.get("text", "")) for it in its if _norm(it.get("text", "")))
        if txt:
            out.append((txt, ""))

    # 书名款单独列出
    for it in title_items:
        t = _norm(it.get("text", ""))
        if t:
            out.append((t, ""))
    return out


def split_toc_frame(text):
    """目录页单框内按「第N回」+ 7字联句切分。

    例：'第九回奉聯露權充小婢' -> ['第九回', '奉聯露權充小婢']
        '南北關雙雙得意訒東西隔舒爺荃' -> ['南北關雙雙得意訒', '東西隔舒爺荃']
    切分依据：回目次之后，回目联句每 7 字一句（弹词体例）。
    """
    t = text.strip()
    if not t:
        return []
    # 先纠正「第X回」里的数字形近误识（士->十 / 子->三 / 大->八 / 於->二 / 1->一）
    t = huifix.fix_hui_numbers(t)
    out = []
    m = RE_HUI_HEAD.search(t)
    if m:
        out.append(t[:m.end()])
        rest = t[m.end():]
    else:
        rest = t
    # 回目联句按 7 字切
    if rest:
        for i in range(0, len(rest), 7):
            seg = rest[i:i + 7]
            if seg:
                out.append(seg)
    return out


def build_toc(ordered_items):
    """重建目录页。

    版式（见 toc_p10.png，实测 p10/p11）：
      上下两个板块，各占整页一半。每板块内竖栏从右向左，栏内自上而下排
      「第N回」+ 其回目联句（每回 2~3 联，每联 7 字）。
      右上有印章覆盖，OCR 常漏字或把「第N回」误识。

    几何事实：
      rx 即行序。上板块条目落在两个 rx 子带：
        回目带 rx ≈ 262-268   续行带 rx ≈ 285-290
      下板块同样：回目带 rx ≈ 808-810，续行带 rx ≈ 829-833
      板块之间 rx 间隙 > 500，远大于带内间隙 < 30。

    算法：
      1. 按 rx 的「大步长间隙」切出上下两板块
      2. 板块内按 rx 排序，得到行序
      3. 逐行解析：以「第N回」开头的行是回目行，其余是续行，
         续行归给最近的上一回目
      4. 跨页合并时按回目号排序（印章漏识会导致缺号）
    返回 [(回目号文本, [联句...]), ...]
    """
    rows = []
    for it in ordered_items:
        t = _norm(it.get("text", ""))
        if not t:
            continue
        rows.append((it["rx0"], it["rx1"], t))
    rows.sort(key=lambda r: r[0])

    # ---- 1. 按 rx 大间隙切板块 ----
    blocks, cur, prev = [], [], None
    for rx0, rx1, t in rows:
        if prev is not None and rx0 - prev > 400:
            blocks.append(cur); cur = []
        cur.append((rx0, rx1, t)); prev = rx0
    if cur:
        blocks.append(cur)

    # ---- 2~3. 逐板块解析 ----
    entries = []
    for blk in blocks:
        seq = []
        for rx0, rx1, t in blk:
            tt = huifix.fix_hui_numbers(t)
            m = RE_HUI_HEAD.search(tt)
            if m:
                hui = tt[:m.end()]
                rest = tt[m.end():]
                segs = [rest[i:i + 7] for i in range(0, len(rest), 7)] if rest else []
                seq.append([hui, [s for s in segs if s]])
            else:
                segs = [t[i:i + 7] for i in range(0, len(t), 7)]
                segs = [s for s in segs if s]
                if seq:
                    seq[-1][1].extend(segs)
                else:
                    seq.append([None, segs])
        entries.extend(seq)

    def hui_num(h):
        if not h:
            return None
        m = re.search(r"第([0-9一二三四五六七八九十百零两]+)回", h)
        if not m:
            return None
        return huifix.cn_to_int(m.group(1))

    # ---- 4. 按号归并 ----
    merged = {}
    orphan = []
    for h, segs in entries:
        n = hui_num(h)
        if n is None:
            orphan.extend(segs)
        else:
            if n not in merged:
                merged[n] = (h, list(segs))
            else:
                merged[n][1].extend(segs)

    # ---- 5. 联句配对 ----
    # 目录体例：每回 2 联（14 字）。
    # 配对原则：优先用「回目所在行内自带的联句」；不足 2 联时，
    # 从几何上紧邻的续行行补齐（续行行 = 该板块内 rx 略大的一行）。
    # 这样既避免跨回乱配，也容忍印章遮挡导致的缺字。
    out = []
    if orphan:
        out.append(("", orphan))
    for n in sorted(merged):
        h, segs = merged[n]
        out.append((h, segs[:2]))
    return out
