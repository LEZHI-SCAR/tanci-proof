"""回目号纠错（第X回 中的数字形近误识）。

原书回目形如「第九回」「第十二一回」，第X位必为汉字数字。
OCR 常见误识（形近）：
    十 -> 士        三 -> 子        八 -> 大        二 -> 於
    一 -> 1 / 士    九 -> 犬        五 -> 弌        七 -> 匕
配合「目录页回目号必须单调递增」可进一步定位。

策略：
  1. 只在「第?回」这一局部模式内修正，绝不动正文
  2. 用字形近邻表 + 上下文（相邻回目号的大小关系）双重确认
"""
import re

RE_HUI_ANY = re.compile(r"第([^回]{1,3})回")
RE_HUI_HEAD = re.compile(r"^第[0-9一二三四五六七八九十百零两]+回")
# 「第X?」末位不是回的情形（第X + 形近回的字）
RE_HUI_NOEND = re.compile(r"第([一二三四五六七八九十零〇]+)([小心目曰同囚司田日凹固囬囘向])")
# 书眉特征：卷次 + 页码（如「捲一」「捲三」「1百玉十一」「1++」）
RE_SHUMEI = re.compile(r"^[捲卷卷0-9壹贰叁肆伍陆柒捌玖拾百十+\-]{1,6}$")
# 版心书名款（如「滿像範生花捲一」「瀟像筆生花日錄」）
RE_XINMING = re.compile(r"[繡瀟滿]像|筆生花|範生花")

# 形近数字误识 -> 正确数字
DIGIT_FIX = {
    "士": "十", "土": "十", "干": "十", "千": "十",
    "子": "三", "孑": "三", "予": "三",
    "大": "八", "太": "八", "犬": "九", "太": "九",
    "於": "二", "方": "二", "万": "二",
    "弌": "一", "兀": "一", "弍": "二", "弎": "三", "肆": "四",
    "伍": "五", "陸": "六", "柒": "七", "捌": "八", "玖": "九", "拾": "十",
    "入": "八", "八": "八", "兮": "八", "穴": "八", "公": "八",
    # 「十」误识为「一」：十七->一七、二十二->二二、三十->三（缺十）
    "一十": "十",
    "1": "一", "2": "二", "3": "三", "4": "四", "5": "五",
    "6": "六", "7": "七", "8": "八", "9": "九",
    "l": "一", "I": "一", "Z": "二",
    "〇": "〇", "○": "〇", "０": "〇",
    # 「廿」= 二十
    "廿": "二十",
}

# 合法数字字
CN_NUM = set("一二三四五六七八九十零〇")

# 「回」被误识成的字（目录/正文中「第X?」的末位）
HUI_FIX = {
    "小": "回", "心": "回", "口": "回", "曰": "回", "同": "回",
    "四": "回", "囚": "回", "司": "回", "田": "回", "日": "回",
    "凹": "回", "固": "回", "囬": "回", "囘": "回", "向": "回",
}


def cn_to_int(s):
    """汉字数字转 int，支持 '十二' '二十一' '十' 等。"""
    if not s:
        return None
    s = s.replace("〇", "零")
    if not all(ch in CN_NUM for ch in s):
        return None
    # 简易解析
    total = 0
    cur = 0
    for ch in s:
        d = "零一二三四五六七八九".index(ch) if ch != "十" else 10
        if ch == "十":
            cur = (cur or 1) * 10
            total += cur
            cur = 0
        elif ch == "零":
            continue
        else:
            cur = d
    total += cur
    return total


def int_to_cn(n):
    if n <= 0:
        return ""
    D = "零一二三四五六七八九"
    if n < 10:
        return D[n]
    if n < 20:
        return "十" + (D[n % 10] if n % 10 else "")
    if n < 100:
        return D[n // 10] + "十" + (D[n % 10] if n % 10 else "")
    return str(n)


def fix_hui_numbers(text, strict=False):
    """修正「第X回」中的数字误识，并修复末位「回」被误识的情况。"""
    def repl(m):
        inner = m.group(1)
        core = inner[:-1]
        if all(ch in CN_NUM for ch in core):
            return m.group(0)                     # 已正确
        fixed = "".join(DIGIT_FIX.get(ch, ch) for ch in core)
        if all(ch in CN_NUM for ch in fixed):
            return "第" + fixed + "回"
        return m.group(0)
    text = RE_HUI_ANY.sub(repl, text)
    # 末位「回」被误识：第十四小 -> 第十四回
    text = RE_HUI_NOEND.sub(lambda m: "第" + m.group(1) + "回", text)
    return text


def is_real_hui(unit, next_unit):
    """判断一个「第X回」单元是否为**真正的回目**，而非书眉误识。

    版面事实（实测 1319 页底稿）：
      * 真回目   ：形如「第九回」，**后面紧跟回目联句**（7 字）
                   例：第九回 → 奉神言權充小婢
      * 书眉误识 : 版心的「卷X」被识成「第X回」，其后为空或为无关内容
                   例：捲一 → 「第一回」；捲三 → 「第三回」
                   且书眉常出现在页首或页尾（idx 很小或很大）
    """
    if not unit:
        return False
    nxt = (next_unit or "").strip()
    if not nxt:
        return False
    # 下一单元是 7 字（或 14 字双联）-> 回目联句
    h = len([c for c in nxt if c not in "，。！？、；：　 \t"])
    return h >= 6


def filter_shumei(page_units):
    """过滤一页内的书眉误识回目。

    page_units: [文本, ...]
    返回过滤后的列表（保留原文内容，仅剔除误识的回目单元）。
    """
    out = []
    n = len(page_units)
    for i, u in enumerate(page_units):
        m = RE_HUI_HEAD.match(u.strip())
        if m:
            nxt = page_units[i + 1] if i + 1 < n else ""
            if not is_real_hui(u, nxt):
                continue
        out.append(u)
    return out


def fix_page_hui(text):
    """页内多目次号，按出现顺序检查单调性并纠正。

    原书目次递增；若某处识别出的数字导致「逆序」，
    尝试在形近候选中找一个使之递增的。
    """
    out = text
    for _ in range(3):
        nums = []
        for m in RE_HUI_ANY.finditer(out):
            inner = m.group(1)
            v = cn_to_int(inner)
            if v is not None:
                nums.append((m.start(), m.end(), v, inner))
        bad = None
        for i in range(1, len(nums)):
            if nums[i][2] <= nums[i - 1][2]:
                bad = i
                break
        if bad is None:
            break
        s, e, v, inner = nums[bad]
        prev_v = nums[bad - 1][2]
        # 在形近候选中找能使序列递增的最小值
        best = None
        for ch, repl in DIGIT_FIX.items():
            if ch in inner:
                cand = "".join(DIGIT_FIX.get(c, c) for c in inner)
                cv = cn_to_int(cand)
                if cv and cv > prev_v and (best is None or cv < best[0]):
                    best = (cv, cand)
        if best:
            out = out[:s] + "第" + best[1] + "回" + out[e:]
        else:
            break
    return out


def fix_hui_sequence(pairs):
    """按「回目号严格递增」约束，纠正一组「第X回」的误识。

    pairs: [(位置, 回目文本, 数字串), ...]  已按出现顺序排列
    返回 [(位置, 纠正后的回目文本), ...]

    原理：目录页/正文的回目号必然严格递增。若某项解析出的数字
    使序列逆序，则在形近候选集中选取能恢复单调性的值。
    """
    vals = []
    for pos, txt, digit in pairs:
        vals.append((pos, txt, digit, cn_to_int(digit)))
    out = []
    prev_v = None
    for pos, txt, digit, v in vals:
        if v is None:
            out.append((pos, txt))
            continue
        if prev_v is not None and v <= prev_v:
            # 尝试形近纠正
            cands = []
            # 逐位尝试替换
            for i in range(len(digit)):
                for ch, repl in DIGIT_FIX.items():
                    if ch == digit[i]:
                        continue
                    nd = digit[:i] + repl + digit[i + 1:]
                    nv = cn_to_int(nd)
                    if nv is not None and nv > prev_v:
                        cands.append((nv, nd))
            # 再尝试整体替换
            nd2 = "".join(DIGIT_FIX.get(c, c) for c in digit)
            nv2 = cn_to_int(nd2)
            if nv2 is not None and nv2 > prev_v:
                cands.append((nv2, nd2))
            if cands:
                cands.sort()
                v, digit = cands[0]
                txt = "第" + digit + "回"
        prev_v = v
        out.append((pos, txt))
    return out
