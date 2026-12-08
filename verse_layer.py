# -*- coding: utf-8 -*-
"""弹词句读规则层 v2 —— 在标点层之上加「体裁约束」。

为什么要这一层
--------------
三步实验（exp_strategy.py）逐步定位了偏差：

  S1 现行（几何强制断句）      逗号 80.8%  句号 17.9%  句均长 6.28
  S2 纯模型（几何只作候选）    逗号 72.0%  句号 26.7%  句均长13.88
  + 先验校准（prior_calib）    逗号 67.6%  句号 31.1%  句均长12.24

残余的两个缺口：
  * 句均长 12.24 vs 基准 6.28 —— **模型把整联韵文当成一个长句**
  * 7 字句 37.4% vs 基准 65.2% —— 同上

原因很清楚：弹词的韵文是**七言联句**，联内两句共用一个韵脚段，
模型（以及任何逐字分类器）没有「联」这个概念，
只会把连排的 14/21/28 字当成一个散文长句。

体裁规则层的做法
----------------
在几何断句之后、模型判标点之前，先做**韵文切分**：

  1. 找出所有长度为 7 的倍数的单元 -> 韵文候选
  2. 候选按 7 字细分成单句（longsplit 已有，但判据过严）
  3. 相邻单句按「末字不同」配成联（《再生缘》实测末字重���率 0.1%）
  4. 联内标点：上联「，」、下联「。」（体裁硬规则）
  5. 散文部分仍由模型决定

这样做的意义：**把体裁知识与语言模型能力分工**——
体裁规则负责「哪里是韵文、怎么断」，模型负责「散文里用什么标点」。
这比让模型端到端学一切更可靠，也更符合「上下文语义权重最大」的要求
（模型仍然独立判断每个散文句的标点类型）。
"""
import os
import config_paths as _cfg
import os, sys, json, re, collections

BASE = _cfg.BASE
sys.path.insert(0, BASE)

import tanci_rules

VERSE = 7

# 回目标题行（「第X回」开头）。这类行**绝不能**参与韵文切分，
# 否则「第三回」会被当作 7 字韵文的一部分切开
# （实测后果：成品出现「第三回平山堂才打氣…」「第一十回上鑑奴在那」等断裂回目）
RE_HUI_TITLE = re.compile(r"^第[0-9一二三四五六七八九十百零两]{1,4}回")
# 回目标题行后**紧跟**联句的形态：「第三回」+ 若干字（联句被误并入同一单元）
RE_HUI_PLUS = re.compile(r"^第[0-9一二三四五六七八九十百零两]{1,4}回(.+)$")


class VerseSegmenter(object):
    """把单元序列中的韵文段切分为七言单句。"""

    def __init__(self, rules=None):
        self.rules = rules or tanci_rules.TanciRules()

    def candidate(self, text):
        """该单元是否是韵文候选（长度为 7 的倍数且 >=14）。"""
        if RE_HUI_TITLE.match(text):
            return False
        n = len(text)
        return n >= VERSE * 2 and n % VERSE == 0

    def split(self, units):
        """units: [(text, punct)] -> [(text, punct)]

        韵文候选被切成 7 字单句；标点暂留空，由后续规则层分配。
        回目标题行**原样保留**（不切、不配对）。

        额外处理：**回目+联句被误并**的情况
        （如「第三回平山堂才打氣錦宜涼館艷集萃花」）。
        这类单元必须拆成「第三回」+ 联句，否则回目无法独立成行，
        排版层就无法把它识别为回目。
        """
        out = []
        for t, p in units:
            if self.candidate(t):
                for i in range(0, len(t), VERSE):
                    s = t[i:i + VERSE]
                    if s:
                        out.append((s, ""))
                continue
            m = RE_HUI_PLUS.match(t.strip())
            if m:
                # 回目 + 后续文字 -> 拆开
                s = t.strip()
                head = s[:len(s) - len(m.group(1))]
                rest = m.group(1)
                out.append((head, ""))
                if rest:
                    # 剩余部分若仍是 7 的倍数，按韵文切
                    if len(rest) >= VERSE * 2 and len(rest) % VERSE == 0:
                        for i in range(0, len(rest), VERSE):
                            out.append((rest[i:i + VERSE], ""))
                    else:
                        out.append((rest, p))
                continue
            out.append((t, p))
        return out

    def assign(self, units, model_predict=None):
        """给切分后的单元分配标点。

        连续的 7 字句会被配成联：
          * 联内第一句 -> 「，」
          * 联内第二句 -> 「。」
        非韵文单元沿用模型给的标点。
        回目标题行不参与配对，标点保持原样。

        model_predict: 可选回调 fn(texts) -> [punct]，用于给未配对的韵文句补标点。
        """
        n = len(units)
        # 找连续的 7 字句段（排除回目标题行）
        is_seven = [len(t) == VERSE and not RE_HUI_TITLE.match(t)
                    for t, _ in units]
        closes = set()      # 应收句号的下标
        pairs = set()       # 参与联配的下标

        i = 0
        while i < n - 1:
            if is_seven[i] and is_seven[i + 1]:
                s1, s2 = units[i][0], units[i + 1][0]
                if self.rules.is_verse_pair(s1, s2):
                    closes.add(i + 1)
                    pairs.add(i); pairs.add(i + 1)
                    i += 2
                    continue
            i += 1

        out = []
        for idx, (t, p) in enumerate(units):
            if idx in closes:
                out.append((t, "。"))
            elif idx in pairs:
                out.append((t, "，"))
            else:
                out.append((t, p))
        return out


if __name__ == "__main__":
    sg = VerseSegmenter()
    POOL = "一二三四五六七八九十甲乙丙丁戊己庚辛壬癸"
    v1 = POOL[:7]
    v2 = POOL[7:14]
    assert len(v1) == 7 and len(v2) == 7
    units = [(v1, ""), (v2, ""),
             ("這是散文一句", "，"), ("又一句散文", "。")]
    s = sg.split(units)
    print("切分后:")
    for t, p in s:
        print("   %-10s %r" % (t, p))
    print("配标点后:")
    for t, p in sg.assign(s):
        print("   %-10s %r" % (t, p))
    # 断言：两个 7 字句应配成联 -> 「，」「。」
    got = [p for t, p in sg.assign(s)]
    assert got[0] == "，" and got[1] == "。", got
    print("OK")
