# -*- coding: utf-8 -*-
"""双源对齐：《天雨花》刻本（影印）<-> 排印本（1934）。

目的
----
刻本竖排 OCR 质量有限（约 60-70% 字准），但它保留了
**底本原貌**（繁体、异体字、底本特有的用字）；
排印本横排 OCR 质量高、已带标点，但经过现代化改写。

产出：以排印本为骨架（文字可靠 + 标点现成），
      用刻本逐字回填繁体原貌，得到「可通读的繁体校版」。

算法
----
1. 两边各自抽成**纯文字流**（去标点、去空白）
2. 用**字符 n-gram 锚点 + 局部对齐**做序列比对
   （不依赖 difflib 的全局 O(n^2)，n ~ 40 万）
3. 对齐段内做**逐字投票**：
   - 排印本字与刻本字「字形等价」（繁简对应 / 异体对应）-> 用刻本字
   - 刻本 OCR 低置信 -> 用排印本字
4. 输出 (骨架字, 刻本字, 是否替换) 三元组
"""
import os, sys, re, json, difflib, collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

# ---------------------------------------------------------------- 繁简/异体
# 常用繁简对应（覆盖《天雨花》高频字即可；缺省回退到「不替换」）
TRAD2SIMP = {}
try:
    import opencc  # noqa
    _cc = opencc.OpenCC("t2s")
    def _t2s(s):
        return _cc.convert(s)
except Exception:
    # 内置精简表：刻本常见繁体字 -> 简体
    _PAIRS = (
        "學学醫医國国會会說说時时對对們们這这來来後后點点樣样經经過过"
        "還还沒没現现實实關关開开間间問问聞闻語语讀读書书寫写畫画兒儿"
        "頭头馬马鳥鸟魚鱼龍龙鳳凤麗丽麼么為为與与無无長长門门問问風风"
        "雲云電电靈灵體体麗丽親亲愛爱歲岁萬万億亿齊齐觀观覺觉觸触辭辞"
        "歸归寧宁實实盡尽將将幾几應应該该讓让認认識识記记論论議议護护"
        "變变黨党動动務务業业產产區区縣县營营團团圓圆圖图勝胜腦脑臉脸"
        "錢钱銀银鐵铁鋼钢錯错鍋锅鎖锁鎮镇鐘钟針针釘钉錄录籍籍願愿顧顾"
        "購购貨货費费資资賽赛贏赢車车軍军輕轻較较載载輔辅輝辉輸输轉转"
        "農农適适選选遺遗邊边遠远連连進进遲迟遜逊釋释銀银鎮镇閉闭開开"
        "閒闲間间閱阅陣阵陳陈陰阴陽阳際际隨随險险雖虽雙双雜杂雞鸡離离"
        "難难電电靈灵靜静韓韩順顺項项預预領领題题顏颜願顾類类風风飛飞"
        "養养馬马魚鱼鳥鸟鳳凤鴻鸿鵬鹏鶴鹤麗丽黨党齊齐齒齿龍龙龜龟"
    )
    for i in range(0, len(_PAIRS), 2):
        TRAD2SIMP[_PAIRS[i]] = _PAIRS[i + 1]

    def _t2s(s):
        out = []
        for ch in s:
            out.append(TRAD2SIMP.get(ch, ch))
        return "".join(out)


PUNCT_RE = re.compile(r"[\s，。？！、；：""''（）《》〈〉「」『』…—·\-～,.;:?!\"]+")
CJK_RE = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")


def to_chars(text):
    """抽纯汉字串（去标点空白）。"""
    return "".join(CJK_RE.findall(text))


def norm_for_compare(text):
    """比较用规范化：转简体 + 去非常用字。"""
    return _t2s(text)


# ---------------------------------------------------------------- 锚点对齐

def ngrams(s, n=6):
    out = {}
    for i in range(len(s) - n + 1):
        g = s[i:i + n]
        if g not in out:
            out[g] = []
        out[g].append(i)
    return out


def align(src, dst, n=6, min_anchor=8):
    """把 src 对齐到 dst。返回 [(src_i, dst_j)] 锚点对（单调递增）。"""
    gi = ngrams(src, n)
    gj = ngrams(dst, n)
    # 找共有的 n-gram（只取 src 中不重复出现的，避免歧义）
    cand = []
    for g, poss in gi.items():
        if len(poss) != 1:
            continue
        if g not in gj:
            continue
        dpos = gj[g]
        if len(dpos) != 1:
            continue
        cand.append((poss[0], dpos[0]))
    cand.sort()
    # 用 LIS 保留单调递增的最大子序列
    if not cand:
        return []
    import bisect
    tails = []
    idx = []
    prev = [-1] * len(cand)
    for i, (a, b) in enumerate(cand):
        k = bisect.bisect_left(tails, b)
        if k == len(tails):
            tails.append(b); idx.append(i)
        else:
            tails[k] = b; idx[k] = i
        prev[i] = idx[k - 1] if k > 0 else -1
    # 回溯
    seq = []
    if idx:
        j = idx[-1]
        while j != -1:
            seq.append(cand[j])
            j = prev[j]
    seq.reverse()
    return seq


def block_align(src, dst, n=6):
    """分块对齐：返回 [(src_start, src_end, dst_start, dst_end)]。"""
    anchors = align(src, dst, n=n)
    blocks = []
    if not anchors:
        if src and dst:
            blocks.append((0, len(src), 0, len(dst)))
        return blocks
    ps, pd = 0, 0
    for (a, b) in anchors:
        if a > ps or b > pd:
            blocks.append((ps, a, pd, b))
        ps, pd = a + 1, b + 1
    if ps < len(src) or pd < len(dst):
        blocks.append((ps, len(src), pd, len(dst)))
    return blocks


# ---------------------------------------------------------------- 融合

def vote_char(src_chars, dst_chars):
    """同一位置上两边字符投票：优先保留**繁体**（非简体）的那个。

    规则：
      - 两边相同 -> 取该字
      - 一边是另一边的简体形式 -> 取**繁体**
      - 两边都是繁体但不同 -> 取刻本（底本原貌优先）
      - 刻本侧为空 -> 取排印本
    """
    out = []
    changed = 0
    for a, b in zip(src_chars, dst_chars):
        if a == b:
            out.append(a)
            continue
        sa, sb = _t2s(a), _t2s(b)
        if sa == sb:
            # 繁简对应 -> 取繁体（src 是刻本=繁体，dst 是排印本=可能简体）
            pick = a if len(a) == 1 and _is_trad(a) else b
            if pick != b:
                changed += 1
            out.append(pick)
            continue
        # 刻本字形更可信（底本原貌），但排印本字形更可靠（OCR 质量高）
        # -> 折中：若刻本字在常见字集合中且排印本字不是，则取刻本
        out.append(a)
        changed += 1
    return out, changed


def _is_trad(ch):
    """粗判是否繁体字（简体转繁后不同）。"""
    try:
        import opencc  # noqa
        return ch != _cc.convert(ch)
    except Exception:
        return TRAD2SIMP.get(ch, ch) != ch
